"""Blind advisory judging for completed comparison cells."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError, model_validator

from advanced_rag.comparison import COMPARISON_TARGETS
from advanced_rag.config import Settings
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.models import (
    ComparisonCell,
    ComparisonStatus,
    ComparisonTarget,
    JudgeReport,
    JudgeScore,
)
from advanced_rag.retrieval.rewriting import strip_code_fence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FULL_COMPARISON_TARGET_COUNT = len(COMPARISON_TARGETS)


class JudgeChatClient(Protocol):
    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str: ...


class _RawJudgeScore(BaseModel):
    label: str = Field(pattern=r"^[A-L]$")
    grounding: float = Field(ge=0, le=5)
    completeness: float = Field(ge=0, le=5)
    citation_quality: float = Field(ge=0, le=5)
    clarity: float = Field(ge=0, le=5)
    rationale: str = Field(min_length=1)


class _RawJudgeResponse(BaseModel):
    scores: list[_RawJudgeScore] = Field(min_length=2, max_length=12)
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def labels_are_unique(self) -> _RawJudgeResponse:
        labels = [score.label for score in self.scores]
        if len(labels) != len(set(labels)):
            raise ValueError("judge labels must be unique")
        return self


class OpenRouterJudge:
    def __init__(
        self,
        settings: Settings,
        *,
        chat_client: JudgeChatClient | None = None,
        prompt_path: Path = PROJECT_ROOT / "prompts/judge.md",
        randomizer: random.Random | None = None,
    ) -> None:
        if not settings.openrouter_judge_model:
            raise RuntimeError("OPENROUTER_JUDGE_MODEL is required for comparison judging")
        self.chat_client = chat_client or OpenRouterChatClient(
            settings, model=settings.openrouter_judge_model
        )
        self.prompt = prompt_path.read_text(encoding="utf-8")
        self.randomizer = randomizer or random.Random()

    def evaluate(self, question: str, cells: list[ComparisonCell]) -> JudgeReport:
        successful = [
            cell
            for cell in cells
            if cell.status is ComparisonStatus.SUCCESS and cell.answer is not None
        ]
        if len(successful) < 2:
            raise ValueError("at least two successful answers are required for judging")
        shuffled = list(successful)
        self.randomizer.shuffle(shuffled)
        labels = [chr(ord("A") + index) for index in range(len(shuffled))]
        mapping = {
            label: ComparisonTarget(
                suite=cell.target.suite,
                framework=cell.target.framework,
            )
            for label, cell in zip(labels, shuffled, strict=True)
        }
        payload = {
            "question": question,
            "candidates": [
                self._candidate(label, cell) for label, cell in zip(labels, shuffled, strict=True)
            ],
        }
        user = json.dumps(payload, ensure_ascii=False)
        raw = self.chat_client.complete(system=self.prompt, user=user, temperature=0.0)
        try:
            parsed = self._parse(raw, set(labels))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            repair_payload = {
                "instruction": "Return corrected JSON only, following the original schema.",
                "validation_error": str(exc)[:1000],
                "original_response": raw[:12000],
                "original_input": payload,
            }
            repaired = self.chat_client.complete(
                system=self.prompt,
                user=json.dumps(repair_payload, ensure_ascii=False),
                temperature=0.0,
            )
            parsed = self._parse(repaired, set(labels))

        scores = [JudgeScore(**score.model_dump()) for score in parsed.scores]
        scores.sort(key=lambda score: (-score.overall, score.label))
        ranking = [score.label for score in scores]
        is_tie = len(scores) > 1 and scores[0].overall - scores[1].overall < 0.25
        return JudgeReport(
            scores=scores,
            ranking=ranking,
            candidate_mapping=mapping,
            winner_label=None if is_tie else ranking[0],
            is_tie=is_tie,
            partial=len(successful) < FULL_COMPARISON_TARGET_COUNT,
            summary=parsed.summary,
        )

    @staticmethod
    def _parse(raw: str, expected_labels: set[str]) -> _RawJudgeResponse:
        payload: Any = json.loads(strip_code_fence(raw))
        parsed = _RawJudgeResponse.model_validate(payload)
        labels = {score.label for score in parsed.scores}
        if labels != expected_labels:
            raise ValueError("judge response labels do not match the candidates")
        return parsed

    @staticmethod
    def _candidate(label: str, cell: ComparisonCell) -> dict[str, Any]:
        if cell.answer is None:
            raise ValueError("candidate must have an answer")
        answer = cell.answer
        by_id = {source.source_id: source for source in answer.evidence.sources}
        cited_ids = [citation.source_id for citation in answer.citations]
        selected_ids = cited_ids[:8] if cited_ids else list(by_id)[:3]
        evidence = []
        for source_id in selected_ids:
            source = by_id.get(source_id)
            if source is None:
                continue
            evidence.append(
                {
                    "source_id": source.source_id,
                    "title": source.title,
                    "page": source.page,
                    "official_url": source.official_url,
                    "content": (source.content or "")[:1500],
                }
            )
        return {
            "label": label,
            "answer": answer.answer,
            "citations": cited_ids,
            "evidence": evidence,
        }
