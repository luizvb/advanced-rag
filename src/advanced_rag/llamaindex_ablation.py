"""Controlled multi-turn ablation for LlamaIndex retrieval/synthesis settings."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from advanced_rag.comparison import (
    SUITE_DEFINITIONS,
    RuntimeCellFactory,
    build_suite_filters,
    sanitize_error,
)
from advanced_rag.config import Settings
from advanced_rag.frameworks.base import FrameworkRunner
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.models import (
    ComparisonRequest,
    FrameworkKind,
    MultiTurnScore,
    RagSuite,
    RerankerKind,
)
from advanced_rag.retrieval.rewriting import strip_code_fence
from advanced_rag.runtime import build_framework, build_retrieval_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_JUDGE_EVIDENCE_SOURCES = 4


class AblationDataset(BaseModel):
    name: str = Field(min_length=1)
    questions: list[str] = Field(min_length=2, max_length=10)


class AblationEvidence(BaseModel):
    source_id: str
    title: str
    page: int | None = None
    official_url: str | None = None
    content: str = ""


class AblationTurnResult(BaseModel):
    turn: int = Field(ge=1)
    question: str
    status: str
    elapsed_ms: float
    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence: list[AblationEvidence] = Field(default_factory=list)
    evidence_source_count: int = 0
    retrieval_timings_ms: dict[str, float] = Field(default_factory=dict)
    degraded_features: list[str] = Field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class LlamaIndexVariant:
    name: str
    max_catalog_documents: int
    max_content_chunks: int
    context_token_limit: int
    max_query_rewrites: int


@dataclass(frozen=True)
class AblationCandidate:
    candidate_id: str
    suite: RagSuite
    framework: FrameworkKind
    runner: FrameworkRunner
    variant: LlamaIndexVariant | None = None


LLAMAINDEX_VARIANTS: tuple[LlamaIndexVariant, ...] = (
    LlamaIndexVariant("li-current", 6, 8, 6000, 1),
    LlamaIndexVariant("li-no-catalog", 0, 8, 6000, 1),
    LlamaIndexVariant("li-wide", 6, 12, 12000, 1),
    LlamaIndexVariant("li-wide-rewrite", 0, 12, 12000, 3),
)


class AblationJudgeChatClient(Protocol):
    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str: ...


class _AblationJudgeResponse(BaseModel):
    scores: list[MultiTurnScore] = Field(min_length=2, max_length=6)
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def labels_are_unique(self) -> _AblationJudgeResponse:
        labels = [score.label for score in self.scores]
        if len(labels) != len(set(labels)):
            raise ValueError("judge labels must be unique")
        return self


class BlindAblationJudge:
    def __init__(
        self,
        settings: Settings,
        *,
        chat_client: AblationJudgeChatClient | None = None,
        prompt_path: Path = PROJECT_ROOT / "prompts/multiturn_judge.md",
    ) -> None:
        if not settings.openrouter_judge_model:
            raise RuntimeError("OPENROUTER_JUDGE_MODEL is required for ablation judging")
        self.chat_client = chat_client or OpenRouterChatClient(
            settings, model=settings.openrouter_judge_model
        )
        self.prompt = prompt_path.read_text(encoding="utf-8")

    def evaluate(
        self,
        candidates: dict[str, list[AblationTurnResult]],
        *,
        seed: int,
    ) -> dict[str, Any]:
        eligible = [
            (candidate_id, _judge_transcript(turns))
            for candidate_id, turns in candidates.items()
            if sum(turn.status == "success" for turn in turns) >= 2
        ]
        if not 2 <= len(eligible) <= 6:
            raise ValueError("ablation judge requires between two and six eligible candidates")
        random.Random(seed).shuffle(eligible)
        labels = [chr(ord("A") + index) for index in range(len(eligible))]
        mapping = {
            label: candidate_id for label, (candidate_id, _) in zip(labels, eligible, strict=True)
        }
        turn_count = max(len(transcript) for _, transcript in eligible)
        payload = {
            "turn_count": turn_count,
            "candidates": [
                {"label": label, "turns": transcript}
                for label, (_, transcript) in zip(labels, eligible, strict=True)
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

        scores = sorted(parsed.scores, key=lambda item: (-item.overall, item.label))
        best = scores[0].overall
        tied = [mapping[score.label] for score in scores if best - score.overall < 0.25]
        return {
            "seed": seed,
            "candidate_mapping": mapping,
            "scores": [
                {"candidate_id": mapping[score.label], **score.model_dump(mode="json")}
                for score in scores
            ],
            "winner": mapping[scores[0].label] if len(tied) == 1 else None,
            "ties": tied if len(tied) > 1 else [],
            "summary": parsed.summary,
            "partial": any(len(transcript) < turn_count for _, transcript in eligible),
        }

    @staticmethod
    def _parse(raw: str, expected_labels: set[str]) -> _AblationJudgeResponse:
        payload: Any = json.loads(strip_code_fence(raw))
        parsed = _AblationJudgeResponse.model_validate(payload)
        if {score.label for score in parsed.scores} != expected_labels:
            raise ValueError("judge labels do not match the candidates")
        return parsed


def load_ablation_dataset(path: Path) -> AblationDataset:
    payload: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AblationDataset.model_validate(payload)


def build_ablation_candidates(
    settings: Settings,
    request: ComparisonRequest,
) -> list[AblationCandidate]:
    factory = RuntimeCellFactory(settings, reranker_override=RerankerKind.NONE)
    candidates: list[AblationCandidate] = []
    for suite in RagSuite:
        for framework, name in (
            (FrameworkKind.GOOGLE_ADK, "control-adk"),
            (FrameworkKind.AGNO, "control-agno"),
        ):
            target = _target(suite, framework)
            candidates.append(
                AblationCandidate(
                    candidate_id=f"{suite.value}/{name}",
                    suite=suite,
                    framework=framework,
                    runner=factory(target, request),
                )
            )
        for variant in LLAMAINDEX_VARIANTS:
            candidates.append(
                AblationCandidate(
                    candidate_id=f"{suite.value}/{variant.name}",
                    suite=suite,
                    framework=FrameworkKind.LLAMA_INDEX,
                    runner=_build_variant_runner(factory, suite, request, variant),
                    variant=variant,
                )
            )
    return candidates


def execute_ablation_candidates(
    candidates: list[AblationCandidate],
    questions: list[str],
    *,
    max_workers: int = 6,
    on_complete: Callable[[int, int, str, AblationTurnResult], None] | None = None,
) -> dict[str, list[AblationTurnResult]]:
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("candidate ids must be unique")
    histories = {candidate.candidate_id: [] for candidate in candidates}
    results = {candidate.candidate_id: [] for candidate in candidates}
    workers = max(1, min(max_workers, len(candidates)))
    for turn, question in enumerate(questions, start=1):
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="advanced-rag-llamaindex-ablation",
        ) as executor:
            futures = {
                executor.submit(
                    _run_candidate,
                    candidate,
                    turn,
                    question,
                    list(histories[candidate.candidate_id]),
                ): candidate
                for candidate in candidates
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                candidate = futures[future]
                result = future.result()
                results[candidate.candidate_id].append(result)
                if result.status == "success" and result.answer is not None:
                    histories[candidate.candidate_id].extend(
                        [f"Usuário: {question}", f"Assistente: {result.answer}"]
                    )
                if on_complete is not None:
                    on_complete(turn, completed, candidate.candidate_id, result)
    return results


def run_llamaindex_ablation(
    settings: Settings,
    dataset: AblationDataset,
    *,
    max_workers: int = 6,
    judge_repetitions: int = 3,
    on_complete: Callable[[int, int, str, AblationTurnResult], None] | None = None,
) -> dict[str, Any]:
    if judge_repetitions < 1:
        raise ValueError("judge_repetitions must be at least one")
    started_at = datetime.now(UTC)
    request = ComparisonRequest(question=dataset.questions[0])
    candidates = build_ablation_candidates(settings, request)
    turns = execute_ablation_candidates(
        candidates,
        dataset.questions,
        max_workers=max_workers,
        on_complete=on_complete,
    )
    judge = BlindAblationJudge(settings)
    judgments: dict[str, list[dict[str, Any]]] = {}
    for suite_index, suite in enumerate(RagSuite):
        suite_turns = {
            candidate_id: candidate_turns
            for candidate_id, candidate_turns in turns.items()
            if candidate_id.startswith(f"{suite.value}/")
        }
        judgments[suite.value] = [
            judge.evaluate(
                suite_turns,
                seed=20260720 + suite_index * 100 + repetition,
            )
            for repetition in range(1, judge_repetitions + 1)
        ]
    aggregates = _aggregate_candidates(candidates, turns, judgments)
    return {
        "dataset": dataset.model_dump(mode="json"),
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "settings": {
            "generation_model": settings.openrouter_chat_model,
            "judge_model": settings.openrouter_judge_model,
            "reranker": RerankerKind.NONE.value,
            "max_workers": max_workers,
            "judge_repetitions": judge_repetitions,
        },
        "variants": [variant.__dict__ for variant in LLAMAINDEX_VARIANTS],
        "aggregates": aggregates,
        "recommendation": recommend_ablation_configuration(aggregates),
        "judgments": judgments,
        "turns": {
            candidate_id: [turn.model_dump(mode="json") for turn in candidate_turns]
            for candidate_id, candidate_turns in turns.items()
        },
    }


def _target(suite: RagSuite, framework: FrameworkKind) -> Any:
    from advanced_rag.models import ComparisonTarget

    return ComparisonTarget(suite=suite, framework=framework)


def _build_variant_runner(
    factory: RuntimeCellFactory,
    suite: RagSuite,
    request: ComparisonRequest,
    variant: LlamaIndexVariant,
) -> FrameworkRunner:
    definition = SUITE_DEFINITIONS[suite]
    suite_settings = factory.suite_settings[suite].model_copy(
        update={
            "llama_index_max_catalog_documents": variant.max_catalog_documents,
            "llama_index_max_content_chunks": variant.max_content_chunks,
            "llama_index_context_token_limit": variant.context_token_limit,
            "max_query_rewrites": variant.max_query_rewrites,
        }
    )
    pipeline = build_retrieval_pipeline(
        definition.backend,
        suite_settings,
        default_filters=build_suite_filters(suite, request.filters),
        default_tenant_id=request.tenant_id,
        embedding_provider=factory.embedding_provider,
        reranker=factory.rerankers[RerankerKind.NONE],
        store=factory.stores[suite],
    )
    return build_framework(FrameworkKind.LLAMA_INDEX, pipeline, suite_settings)


def _run_candidate(
    candidate: AblationCandidate,
    turn: int,
    question: str,
    history: list[str],
) -> AblationTurnResult:
    started = perf_counter()
    try:
        answer = candidate.runner.ask(question, conversation=history)
        by_id = {source.source_id: source for source in answer.evidence.sources}
        cited_ids = [citation.source_id for citation in answer.citations]
        selected_ids = cited_ids[:MAX_JUDGE_EVIDENCE_SOURCES] if cited_ids else list(by_id)[:1]
        timings: dict[str, float] = {}
        degraded: set[str] = set()
        for step in answer.evidence.steps:
            degraded.update(step.degraded_features)
            for name, value in step.timings_ms.items():
                timings[name] = timings.get(name, 0.0) + value
        return AblationTurnResult(
            turn=turn,
            question=question,
            status="success",
            elapsed_ms=_elapsed_ms(started),
            answer=answer.answer,
            citations=cited_ids,
            evidence=[
                AblationEvidence(
                    source_id=source_id,
                    title=by_id[source_id].title,
                    page=by_id[source_id].page,
                    official_url=by_id[source_id].official_url,
                    content=(by_id[source_id].content or "")[:500],
                )
                for source_id in selected_ids
                if source_id in by_id
            ],
            evidence_source_count=len(answer.evidence.sources),
            retrieval_timings_ms=timings,
            degraded_features=sorted(degraded),
        )
    except Exception as exc:
        return AblationTurnResult(
            turn=turn,
            question=question,
            status="error",
            elapsed_ms=_elapsed_ms(started),
            error=sanitize_error(exc),
        )


def _judge_transcript(turns: list[AblationTurnResult]) -> list[dict[str, Any]]:
    transcript = []
    for turn in turns:
        if turn.status != "success" or turn.answer is None:
            continue
        included_ids = {item.source_id for item in turn.evidence}
        omitted_ids = [source_id for source_id in turn.citations if source_id not in included_ids]
        transcript.append(
            {
                "turn": turn.turn,
                "question": turn.question,
                "standalone_question": turn.question,
                "answer": (turn.answer or "")[:1200],
                "citations": turn.citations[:8],
                "evidence": [item.model_dump(mode="json") for item in turn.evidence],
                "evidence_truncated": bool(omitted_ids),
                "omitted_citation_ids": omitted_ids,
            }
        )
    return transcript


def _aggregate_candidates(
    candidates: list[AblationCandidate],
    turns: dict[str, list[AblationTurnResult]],
    judgments: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    scores_by_candidate: dict[str, list[dict[str, Any]]] = {
        candidate.candidate_id: [] for candidate in candidates
    }
    wins: Counter[str] = Counter()
    ties: Counter[str] = Counter()
    for reports in judgments.values():
        for report in reports:
            for score in report["scores"]:
                scores_by_candidate[score["candidate_id"]].append(score)
            if report["winner"]:
                wins[report["winner"]] += 1
            ties.update(report["ties"])

    aggregates: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_turns = turns[candidate.candidate_id]
        successful = [turn for turn in candidate_turns if turn.status == "success"]
        score_samples = scores_by_candidate[candidate.candidate_id]
        timing_names = {name for turn in successful for name in turn.retrieval_timings_ms}
        aggregates[candidate.candidate_id] = {
            "suite": candidate.suite.value,
            "framework": candidate.framework.value,
            "variant": candidate.variant.name if candidate.variant else None,
            "successful_turns": len(successful),
            "errors": len(candidate_turns) - len(successful),
            "mean_latency_ms": _mean([turn.elapsed_ms for turn in candidate_turns]),
            "mean_citations": _mean([float(len(turn.citations)) for turn in successful]),
            "mean_evidence_sources": _mean(
                [float(turn.evidence_source_count) for turn in successful]
            ),
            "degraded_features": sorted(
                {feature for turn in successful for feature in turn.degraded_features}
            ),
            "mean_retrieval_timings_ms": {
                name: _mean(
                    [
                        turn.retrieval_timings_ms[name]
                        for turn in successful
                        if name in turn.retrieval_timings_ms
                    ]
                )
                for name in sorted(timing_names)
            },
            "judge": _aggregate_judge_scores(score_samples),
            "judge_wins": wins[candidate.candidate_id],
            "judge_ties": ties[candidate.candidate_id],
        }
    return aggregates


def _aggregate_judge_scores(samples: list[dict[str, Any]]) -> dict[str, Any]:
    dimensions = (
        "overall",
        "context_retention",
        "grounding",
        "consistency",
        "citation_quality",
        "hallucination_control",
    )
    return {
        **{
            f"{dimension}_mean": _mean([float(sample[dimension]) for sample in samples])
            for dimension in dimensions
        },
        "overall_stddev": round(pstdev(float(sample["overall"]) for sample in samples), 3)
        if len(samples) > 1
        else 0.0,
        "hallucination_flags": sorted(
            {str(flag) for sample in samples for flag in sample.get("hallucination_flags", [])}
        ),
        "rationales": [str(sample["rationale"]) for sample in samples],
    }


def recommend_ablation_configuration(
    aggregates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    evaluations: dict[str, dict[str, Any]] = {}
    for variant in LLAMAINDEX_VARIANTS[1:]:
        backend_checks = []
        deltas = []
        for suite in RagSuite:
            baseline = aggregates[f"{suite.value}/li-current"]
            candidate = aggregates[f"{suite.value}/{variant.name}"]
            score_delta = round(
                candidate["judge"]["overall_mean"] - baseline["judge"]["overall_mean"],
                3,
            )
            deltas.append(score_delta)
            backend_checks.append(
                {
                    "suite": suite.value,
                    "score_delta": score_delta,
                    "zero_errors": candidate["errors"] == 0,
                    "citation_not_lower": (
                        candidate["judge"]["citation_quality_mean"]
                        >= baseline["judge"]["citation_quality_mean"]
                    ),
                    "latency_within_1_35x": (
                        candidate["mean_latency_ms"] <= baseline["mean_latency_ms"] * 1.35
                    ),
                    "score_delta_at_least_0_35": score_delta >= 0.35,
                }
            )
        passed = all(
            all(
                check[field]
                for field in (
                    "zero_errors",
                    "citation_not_lower",
                    "latency_within_1_35x",
                    "score_delta_at_least_0_35",
                )
            )
            for check in backend_checks
        )
        evaluations[variant.name] = {
            "passed": passed,
            "mean_score_delta": round(mean(deltas), 3),
            "backend_checks": backend_checks,
        }
    passing = [name for name, result in evaluations.items() if result["passed"]]
    selected = (
        max(passing, key=lambda name: evaluations[name]["mean_score_delta"]) if passing else None
    )
    return {
        "decision": "go" if selected else "keep",
        "selected_variant": selected,
        "evaluations": evaluations,
        "note": (
            "A passing static variant can proceed to regression before becoming the default."
            if selected
            else "No static variant met the cross-backend threshold; keep the production default."
        ),
    }


def _mean(values: list[float]) -> float:
    return round(mean(values), 3) if values else 0.0


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)
