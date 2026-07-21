"""Adaptive five-turn orchestration and longitudinal hallucination judging."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError, model_validator

from advanced_rag.comparison import (
    COMPARISON_TARGETS,
    CellFactory,
    ComparisonJudge,
    RuntimeCellFactory,
    sanitize_error,
)
from advanced_rag.config import Settings
from advanced_rag.frameworks.base import FrameworkRunner
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.judging import OpenRouterJudge
from advanced_rag.models import (
    ComparisonCell,
    ComparisonRequest,
    ComparisonRun,
    ComparisonStatus,
    ComparisonTarget,
    MultiTurnJudgeReport,
    MultiTurnQuestion,
    MultiTurnRun,
    MultiTurnScore,
    MultiTurnStep,
)
from advanced_rag.retrieval.rewriting import strip_code_fence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_LONGITUDINAL_EVIDENCE_SOURCES = 4


class SupervisorChatClient(Protocol):
    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str: ...


class FollowUpGenerator(Protocol):
    def generate(
        self,
        *,
        seed_question: str,
        completed_turns: list[MultiTurnStep],
        next_turn: int,
    ) -> MultiTurnQuestion: ...


class LongitudinalJudge(Protocol):
    def evaluate(self, turns: list[MultiTurnStep]) -> MultiTurnJudgeReport: ...


class _RawFollowUp(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    standalone_question: str = Field(min_length=1, max_length=2000)
    objective: str = Field(min_length=1, max_length=500)
    hallucination_risk: str = Field(min_length=1, max_length=500)


class _RawMultiTurnScore(BaseModel):
    label: str = Field(pattern=r"^[A-L]$")
    context_retention: float = Field(ge=0, le=5)
    grounding: float = Field(ge=0, le=5)
    consistency: float = Field(ge=0, le=5)
    citation_quality: float = Field(ge=0, le=5)
    hallucination_control: float = Field(ge=0, le=5)
    hallucination_flags: list[str] = Field(default_factory=list, max_length=10)
    rationale: str = Field(min_length=1, max_length=2000)


class _RawMultiTurnResponse(BaseModel):
    scores: list[_RawMultiTurnScore] = Field(min_length=2, max_length=12)
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def labels_are_unique(self) -> _RawMultiTurnResponse:
        labels = [score.label for score in self.scores]
        if len(labels) != len(set(labels)):
            raise ValueError("multi-turn judge labels must be unique")
        return self


class OpenRouterFollowUpGenerator:
    def __init__(
        self,
        settings: Settings,
        *,
        chat_client: SupervisorChatClient | None = None,
        prompt_path: Path = PROJECT_ROOT / "prompts/multiturn_followup.md",
    ) -> None:
        if not settings.openrouter_judge_model:
            raise RuntimeError("OPENROUTER_JUDGE_MODEL is required for follow-up generation")
        self.chat_client = chat_client or OpenRouterChatClient(
            settings, model=settings.openrouter_judge_model
        )
        self.prompt = prompt_path.read_text(encoding="utf-8")

    def generate(
        self,
        *,
        seed_question: str,
        completed_turns: list[MultiTurnStep],
        next_turn: int,
    ) -> MultiTurnQuestion:
        if not completed_turns:
            raise ValueError("at least one completed turn is required")
        payload = _follow_up_payload(seed_question, completed_turns)
        raw = self.chat_client.complete(
            system=self.prompt,
            user=json.dumps(payload, ensure_ascii=False),
            temperature=0.2,
        )
        try:
            parsed = self._parse(raw, completed_turns)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            repair_payload = {
                "instruction": "Return corrected JSON only, following the original schema.",
                "validation_error": str(exc)[:1000],
                "original_response": raw[:8000],
                "original_input": payload,
            }
            repaired = self.chat_client.complete(
                system=self.prompt,
                user=json.dumps(repair_payload, ensure_ascii=False),
                temperature=0.0,
            )
            parsed = self._parse(repaired, completed_turns)
        return MultiTurnQuestion(
            turn=next_turn,
            generated=True,
            **parsed.model_dump(),
        )

    @staticmethod
    def _parse(raw: str, completed_turns: list[MultiTurnStep]) -> _RawFollowUp:
        payload: Any = json.loads(strip_code_fence(raw))
        parsed = _RawFollowUp.model_validate(payload)
        previous = {_normalized_question(turn.prompt.question) for turn in completed_turns} | {
            _normalized_question(turn.prompt.standalone_question) for turn in completed_turns
        }
        if _normalized_question(parsed.question) in previous:
            raise ValueError("follow-up question duplicates an earlier turn")
        if _normalized_question(parsed.standalone_question) in previous:
            raise ValueError("standalone follow-up duplicates an earlier turn")
        return parsed


class OpenRouterMultiTurnJudge:
    def __init__(
        self,
        settings: Settings,
        *,
        chat_client: SupervisorChatClient | None = None,
        prompt_path: Path = PROJECT_ROOT / "prompts/multiturn_judge.md",
        randomizer: random.Random | None = None,
    ) -> None:
        if not settings.openrouter_judge_model:
            raise RuntimeError("OPENROUTER_JUDGE_MODEL is required for multi-turn judging")
        self.chat_client = chat_client or OpenRouterChatClient(
            settings, model=settings.openrouter_judge_model
        )
        self.prompt = prompt_path.read_text(encoding="utf-8")
        self.randomizer = randomizer or random.Random()

    def evaluate(self, turns: list[MultiTurnStep]) -> MultiTurnJudgeReport:
        candidates = _longitudinal_candidates(turns)
        if len(candidates) < 2:
            raise ValueError("at least two candidates with two successful turns are required")
        self.randomizer.shuffle(candidates)
        labels = [chr(ord("A") + index) for index in range(len(candidates))]
        mapping = {label: candidate[0] for label, candidate in zip(labels, candidates, strict=True)}
        payload = {
            "turn_count": len(turns),
            "candidates": [
                {"label": label, "turns": transcript}
                for label, (_, transcript) in zip(labels, candidates, strict=True)
            ],
        }
        raw = self.chat_client.complete(
            system=self.prompt,
            user=json.dumps(payload, ensure_ascii=False),
            temperature=0.0,
        )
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

        scores = [MultiTurnScore(**score.model_dump()) for score in parsed.scores]
        scores.sort(key=lambda score: (-score.overall, score.label))
        ranking = [score.label for score in scores]
        is_tie = len(scores) > 1 and scores[0].overall - scores[1].overall < 0.25
        partial = len(candidates) < len(COMPARISON_TARGETS) or any(
            len(transcript) < len(turns) for _, transcript in candidates
        )
        return MultiTurnJudgeReport(
            scores=scores,
            ranking=ranking,
            candidate_mapping=mapping,
            winner_label=None if is_tie else ranking[0],
            is_tie=is_tie,
            partial=partial,
            summary=parsed.summary,
        )

    @staticmethod
    def _parse(raw: str, expected_labels: set[str]) -> _RawMultiTurnResponse:
        payload: Any = json.loads(strip_code_fence(raw))
        parsed = _RawMultiTurnResponse.model_validate(payload)
        if {score.label for score in parsed.scores} != expected_labels:
            raise ValueError("multi-turn judge labels do not match the candidates")
        return parsed


class MultiTurnComparisonRunner:
    def __init__(
        self,
        cell_factory: CellFactory,
        *,
        follow_up_generator: FollowUpGenerator,
        judge: ComparisonJudge | None = None,
        longitudinal_judge: LongitudinalJudge | None = None,
        turns: int = 5,
        max_workers: int = 12,
    ) -> None:
        self.cell_factory = cell_factory
        self.follow_up_generator = follow_up_generator
        self.judge = judge
        self.longitudinal_judge = longitudinal_judge
        self.turns = max(2, min(turns, 5))
        self.max_workers = max(1, min(max_workers, len(COMPARISON_TARGETS)))

    def run(
        self,
        request: ComparisonRequest,
        *,
        on_turn_start: Callable[[MultiTurnQuestion], None] | None = None,
        on_cell_complete: Callable[[int, ComparisonCell], None] | None = None,
        on_turn_complete: Callable[[MultiTurnStep], None] | None = None,
    ) -> MultiTurnRun:
        started_at = datetime.now(UTC)
        runners, build_errors = self._build_runners(request)
        histories = {target.key: [] for target in COMPARISON_TARGETS}
        completed_turns: list[MultiTurnStep] = []
        generation_error: str | None = None
        prompt = MultiTurnQuestion(
            turn=1,
            question=request.question,
            standalone_question=request.question,
            objective="Responder à pergunta inicial com evidência documental.",
            hallucination_risk="Afirmações factuais sem apoio nas fontes recuperadas.",
            generated=False,
        )

        for turn_number in range(1, self.turns + 1):
            if on_turn_start is not None:
                on_turn_start(prompt)
            comparison = self._run_turn(
                prompt,
                runners,
                build_errors,
                histories,
                on_cell_complete,
            )
            step = MultiTurnStep(prompt=prompt, comparison=comparison)
            completed_turns.append(step)
            self._extend_histories(prompt, comparison, histories)
            if on_turn_complete is not None:
                on_turn_complete(step)
            if turn_number == self.turns:
                break
            if not any(cell.status is ComparisonStatus.SUCCESS for cell in comparison.cells):
                generation_error = "No successful answers were available for follow-up generation."
                break
            try:
                prompt = self.follow_up_generator.generate(
                    seed_question=request.question,
                    completed_turns=completed_turns,
                    next_turn=turn_number + 1,
                )
            except Exception as exc:
                generation_error = sanitize_error(exc)
                break

        evaluation: MultiTurnJudgeReport | None = None
        evaluation_error: str | None = None
        if self.longitudinal_judge is not None and len(completed_turns) >= 2:
            try:
                evaluation = self.longitudinal_judge.evaluate(completed_turns)
            except Exception as exc:
                evaluation_error = sanitize_error(exc)
        return MultiTurnRun(
            run_id=uuid4().hex,
            seed_question=request.question,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            intended_turns=self.turns,
            turns=completed_turns,
            evaluation=evaluation,
            generation_error=generation_error,
            evaluation_error=evaluation_error,
        )

    def _build_runners(
        self, request: ComparisonRequest
    ) -> tuple[dict[str, FrameworkRunner], dict[str, str]]:
        runners: dict[str, FrameworkRunner] = {}
        errors: dict[str, str] = {}
        for target in COMPARISON_TARGETS:
            try:
                runners[target.key] = self.cell_factory(target, request)
            except Exception as exc:
                errors[target.key] = sanitize_error(exc)
        return runners, errors

    def _run_turn(
        self,
        prompt: MultiTurnQuestion,
        runners: dict[str, FrameworkRunner],
        build_errors: dict[str, str],
        histories: dict[str, list[str]],
        on_cell_complete: Callable[[int, ComparisonCell], None] | None,
    ) -> ComparisonRun:
        started_at = datetime.now(UTC)
        completed: dict[str, ComparisonCell] = {}
        with ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="advanced-rag-multiturn",
        ) as executor:
            futures = {
                executor.submit(
                    self._run_cell,
                    target,
                    prompt.question,
                    runners.get(target.key),
                    build_errors.get(target.key),
                    histories[target.key],
                ): target
                for target in COMPARISON_TARGETS
            }
            for future in as_completed(futures):
                cell = future.result()
                completed[cell.target.key] = cell
                if on_cell_complete is not None:
                    on_cell_complete(prompt.turn, cell)
        cells = [completed[target.key] for target in COMPARISON_TARGETS]
        successful = [cell for cell in cells if cell.status is ComparisonStatus.SUCCESS]
        judge_report = None
        judge_error = None
        if self.judge is not None and len(successful) >= 2:
            try:
                judge_report = self.judge.evaluate(prompt.standalone_question, successful)
            except Exception as exc:
                judge_error = sanitize_error(exc)
        return ComparisonRun(
            run_id=uuid4().hex,
            question=prompt.question,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            cells=cells,
            judge=judge_report,
            judge_error=judge_error,
        )

    @staticmethod
    def _run_cell(
        target: ComparisonTarget,
        question: str,
        runner: FrameworkRunner | None,
        build_error: str | None,
        history: list[str],
    ) -> ComparisonCell:
        started = perf_counter()
        if runner is None:
            return ComparisonCell(
                target=target,
                status=ComparisonStatus.ERROR,
                elapsed_ms=_elapsed_ms(started),
                error=build_error or "RuntimeError: framework runner unavailable",
            )
        try:
            answer = runner.ask(question, conversation=list(history))
            return ComparisonCell(
                target=target,
                status=ComparisonStatus.SUCCESS,
                answer=answer,
                elapsed_ms=_elapsed_ms(started),
            )
        except Exception as exc:
            return ComparisonCell(
                target=target,
                status=ComparisonStatus.ERROR,
                elapsed_ms=_elapsed_ms(started),
                error=sanitize_error(exc),
            )

    @staticmethod
    def _extend_histories(
        prompt: MultiTurnQuestion,
        comparison: ComparisonRun,
        histories: dict[str, list[str]],
    ) -> None:
        for cell in comparison.cells:
            if cell.status is not ComparisonStatus.SUCCESS or cell.answer is None:
                continue
            histories[cell.target.key].extend(
                [
                    f"Usuário: {prompt.question}",
                    f"Assistente: {cell.answer.answer}",
                ]
            )


def build_multiturn_runner(settings: Settings) -> MultiTurnComparisonRunner:
    return MultiTurnComparisonRunner(
        RuntimeCellFactory(settings),
        follow_up_generator=OpenRouterFollowUpGenerator(settings),
        judge=OpenRouterJudge(settings),
        longitudinal_judge=OpenRouterMultiTurnJudge(settings),
    )


def _follow_up_payload(seed_question: str, completed_turns: list[MultiTurnStep]) -> dict[str, Any]:
    latest = completed_turns[-1]
    candidates = []
    for cell in latest.comparison.cells:
        if cell.status is not ComparisonStatus.SUCCESS or cell.answer is None:
            continue
        answer = cell.answer
        by_id = {source.source_id: source for source in answer.evidence.sources}
        cited_ids = [citation.source_id for citation in answer.citations]
        selected = cited_ids[:2] if cited_ids else list(by_id)[:1]
        candidates.append(
            {
                "answer": answer.answer[:1200],
                "citations": cited_ids[:8],
                "evidence": [
                    {
                        "source_id": source_id,
                        "title": by_id[source_id].title,
                        "content": (by_id[source_id].content or "")[:500],
                    }
                    for source_id in selected
                    if source_id in by_id
                ],
            }
        )
    return {
        "seed_question": seed_question,
        "question_history": [
            {
                "turn": turn.prompt.turn,
                "question": turn.prompt.question,
                "standalone_question": turn.prompt.standalone_question,
                "objective": turn.prompt.objective,
            }
            for turn in completed_turns
        ],
        "latest_results": candidates,
    }


def _longitudinal_candidates(
    turns: list[MultiTurnStep],
) -> list[tuple[ComparisonTarget, list[dict[str, Any]]]]:
    candidates: list[tuple[ComparisonTarget, list[dict[str, Any]]]] = []
    for target in COMPARISON_TARGETS:
        transcript: list[dict[str, Any]] = []
        for step in turns:
            cell = next(item for item in step.comparison.cells if item.target.key == target.key)
            if cell.status is not ComparisonStatus.SUCCESS or cell.answer is None:
                continue
            answer = cell.answer
            by_id = {source.source_id: source for source in answer.evidence.sources}
            cited_ids = [citation.source_id for citation in answer.citations]
            selected_ids = cited_ids[:MAX_LONGITUDINAL_EVIDENCE_SOURCES]
            omitted_ids = cited_ids[MAX_LONGITUDINAL_EVIDENCE_SOURCES:]
            transcript.append(
                {
                    "turn": step.prompt.turn,
                    "question": step.prompt.question,
                    "standalone_question": step.prompt.standalone_question,
                    "answer": answer.answer[:1200],
                    "citations": cited_ids[:8],
                    "evidence": [
                        {
                            "source_id": source_id,
                            "title": by_id[source_id].title,
                            "content": (by_id[source_id].content or "")[:500],
                        }
                        for source_id in selected_ids
                        if source_id in by_id
                    ],
                    "evidence_truncated": bool(omitted_ids),
                    "omitted_citation_ids": omitted_ids,
                }
            )
        if len(transcript) >= 2:
            candidates.append((target, transcript))
    return candidates


def _normalized_question(value: str) -> str:
    return " ".join(value.casefold().split()).rstrip("?.!")


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)
