"""Small retrieval evaluation harness for JSONL datasets."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, Field

from advanced_rag.comparison import COMPARISON_TARGETS, ComparisonRunner
from advanced_rag.models import (
    AnswerWithCitations,
    ComparisonRequest,
    ComparisonStatus,
    RetrievalRequest,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


def evaluate_dataset(path: Path, pipeline: RetrievalPipeline) -> dict[str, Any]:
    rows = _load_jsonl(path)
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    examples: list[dict[str, Any]] = []
    for row in rows:
        expected = {str(item) for item in row.get("expected_document_ids", [])}
        response = pipeline.retrieve(RetrievalRequest(query=str(row["question"])))
        ranked = list(dict.fromkeys(hit.document_id for hit in response.hits))
        relevant_ranks = [rank for rank, item in enumerate(ranked, start=1) if item in expected]
        recalls.append(len(set(ranked) & expected) / len(expected) if expected else 0.0)
        reciprocal_ranks.append(1.0 / relevant_ranks[0] if relevant_ranks else 0.0)
        gains = [1.0 if item in expected else 0.0 for item in ranked]
        dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
        ideal_count = min(len(expected), len(ranked))
        ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
        ndcgs.append(dcg / ideal if ideal else 0.0)
        examples.append(
            {
                "id": row.get("id"),
                "question": str(row["question"]),
                "expected_document_ids": sorted(expected),
                "ranked_document_ids": ranked,
                "first_relevant_rank": relevant_ranks[0] if relevant_ranks else None,
                "inferred_filters": response.inferred_filters,
                "degraded_features": response.degraded_features,
                "timings_ms": response.timings_ms,
            }
        )
    return {
        "examples": len(rows),
        "recall_at_k": mean(recalls) if recalls else 0.0,
        "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "ndcg_at_k": mean(ndcgs) if ndcgs else 0.0,
        "results": examples,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict) or "question" not in value:
            raise ValueError(f"invalid dataset row {line_number}")
        rows.append(value)
    return rows


class ScenarioRunner(Protocol):
    def ask(self, question: str) -> AnswerWithCitations: ...


class AgentScenario(BaseModel):
    id: str
    description: str
    input: str
    must_contain: list[str] = Field(default_factory=list)
    must_contain_any: list[list[str]] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    evidence_required: bool = True
    citations_required: bool = True
    max_evidence_steps: int = Field(default=3, ge=0, le=10)


class AgentScenarioResult(BaseModel):
    id: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    trace_id: str | None = None


class AgentEvaluationReport(BaseModel):
    examples: int
    passed: int
    failed: int
    pass_rate: float
    scenarios: list[AgentScenarioResult]


def load_agent_scenarios(path: Path) -> list[AgentScenario]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("scenarios"), list):
        raise ValueError(f"agent evaluation must contain a scenarios list: {path}")
    return [AgentScenario.model_validate(item) for item in payload["scenarios"]]


def evaluate_agent_scenarios(path: Path, runner: ScenarioRunner) -> AgentEvaluationReport:
    results: list[AgentScenarioResult] = []
    for scenario in load_agent_scenarios(path):
        answer = runner.ask(scenario.input)
        failures = score_agent_scenario(scenario, answer)
        results.append(
            AgentScenarioResult(
                id=scenario.id,
                passed=not failures,
                failures=failures,
                trace_id=answer.evidence.trace_id,
            )
        )
    passed = sum(result.passed for result in results)
    total = len(results)
    return AgentEvaluationReport(
        examples=total,
        passed=passed,
        failed=total - passed,
        pass_rate=passed / total if total else 0.0,
        scenarios=results,
    )


def score_agent_scenario(scenario: AgentScenario, answer: AnswerWithCitations) -> list[str]:
    normalized = _normalize_eval_text(answer.answer)
    failures: list[str] = []
    for expected in scenario.must_contain:
        if _normalize_eval_text(expected) not in normalized:
            failures.append(f"missing required text: {expected}")
    for choices in scenario.must_contain_any:
        if not any(_normalize_eval_text(choice) in normalized for choice in choices):
            failures.append(f"missing any accepted text: {' | '.join(choices)}")
    for forbidden in scenario.must_not_contain:
        if _normalize_eval_text(forbidden) in normalized:
            failures.append(f"contains forbidden text: {forbidden}")
    if scenario.evidence_required and not answer.evidence.steps:
        failures.append("no evidence steps were captured")
    if scenario.citations_required and not answer.citations:
        failures.append("no cited evidence was captured")
    if len(answer.evidence.steps) > scenario.max_evidence_steps:
        failures.append(f"evidence step budget exceeded: {len(answer.evidence.steps)}")
    return failures


def evaluate_comparison_scenarios(
    path: Path,
    runner: ComparisonRunner,
    *,
    limit: int | None = None,
    repetitions: int = 1,
    on_scenario: Callable[[int, int, AgentScenario], None] | None = None,
) -> dict[str, Any]:
    """Run deterministic assertions and blind judging over every 3x4 cell."""
    scenarios = load_agent_scenarios(path)
    if limit is not None:
        scenarios = scenarios[:limit]
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    aggregates: dict[str, dict[str, Any]] = {
        target.key: {
            "suite": target.suite.value,
            "framework": target.framework.value,
            "successful": 0,
            "errors": 0,
            "deterministic_passes": 0,
            "latencies_ms": [],
            "timing_samples_ms": {},
            "judge_scores": [],
            "judge_wins": 0,
            "judge_ties": 0,
        }
        for target in COMPARISON_TARGETS
    }
    scenario_reports: list[dict[str, Any]] = []
    total = len(scenarios) * repetitions
    for index, (scenario, repetition) in enumerate(
        (
            (scenario, repetition)
            for scenario in scenarios
            for repetition in range(1, repetitions + 1)
        ),
        start=1,
    ):
        if on_scenario is not None:
            on_scenario(index, total, scenario)
        run = runner.run(ComparisonRequest(question=scenario.input))
        scores_by_target: dict[str, dict[str, Any]] = {}
        winner_key: str | None = None
        tie_keys: set[str] = set()
        if run.judge is not None:
            for score in run.judge.scores:
                target = run.judge.candidate_mapping[score.label]
                scores_by_target[target.key] = score.model_dump(mode="json")
            if run.judge.is_tie:
                best = run.judge.scores[0].overall
                tie_keys = {
                    run.judge.candidate_mapping[score.label].key
                    for score in run.judge.scores
                    if best - score.overall < 0.25
                }
            elif run.judge.winner_label is not None:
                winner_key = run.judge.candidate_mapping[run.judge.winner_label].key

        cell_reports: list[dict[str, Any]] = []
        for cell in run.cells:
            key = cell.target.key
            aggregate = aggregates[key]
            if cell.elapsed_ms is not None:
                aggregate["latencies_ms"].append(cell.elapsed_ms)
            if cell.status is ComparisonStatus.ERROR or cell.answer is None:
                aggregate["errors"] += 1
                cell_reports.append(
                    {
                        "target": key,
                        "status": cell.status.value,
                        "elapsed_ms": cell.elapsed_ms,
                        "error": cell.error,
                    }
                )
                continue
            aggregate["successful"] += 1
            failures = score_agent_scenario(scenario, cell.answer)
            if not failures:
                aggregate["deterministic_passes"] += 1
            judge_score = scores_by_target.get(key)
            if judge_score is not None:
                aggregate["judge_scores"].append(judge_score)
            if winner_key == key:
                aggregate["judge_wins"] += 1
            if key in tie_keys:
                aggregate["judge_ties"] += 1
            degraded = sorted(
                {
                    feature
                    for step in cell.answer.evidence.steps
                    for feature in step.degraded_features
                }
            )
            retrieval_timings: dict[str, float] = {}
            for step in cell.answer.evidence.steps:
                for timing_name, timing_value in step.timings_ms.items():
                    retrieval_timings[timing_name] = (
                        retrieval_timings.get(timing_name, 0.0) + timing_value
                    )
                    timing_samples = aggregate["timing_samples_ms"].setdefault(timing_name, [])
                    timing_samples.append(timing_value)
            cell_reports.append(
                {
                    "target": key,
                    "status": cell.status.value,
                    "elapsed_ms": cell.elapsed_ms,
                    "passed": not failures,
                    "failures": failures,
                    "answer": cell.answer.answer,
                    "citations": [
                        citation.model_dump(mode="json", exclude_none=True)
                        for citation in cell.answer.citations
                    ],
                    "evidence_steps": len(cell.answer.evidence.steps),
                    "retrieval_timings_ms": retrieval_timings,
                    "degraded_features": degraded,
                    "judge_score": judge_score,
                }
            )
        scenario_reports.append(
            {
                "id": scenario.id,
                "repetition": repetition,
                "description": scenario.description,
                "question": scenario.input,
                "run_id": run.run_id,
                "cells": cell_reports,
                "judge_summary": run.judge.summary if run.judge else None,
                "judge_error": run.judge_error,
                "judge_winner": winner_key,
                "judge_ties": sorted(tie_keys),
            }
        )

    summaries: dict[str, dict[str, Any]] = {}
    for key, aggregate in aggregates.items():
        latencies = aggregate.pop("latencies_ms")
        judge_scores = aggregate.pop("judge_scores")
        timing_samples = aggregate.pop("timing_samples_ms")
        successful = int(aggregate["successful"])
        summary = dict(aggregate)
        summary["deterministic_pass_rate"] = (
            aggregate["deterministic_passes"] / successful if successful else 0.0
        )
        summary["mean_latency_ms"] = mean(latencies) if latencies else None
        summary["median_latency_ms"] = median(latencies) if latencies else None
        summary["mean_retrieval_timings_ms"] = {
            name: mean(values) for name, values in sorted(timing_samples.items())
        }
        for field in ("overall", "grounding", "completeness", "citation_quality", "clarity"):
            values = [float(score[field]) for score in judge_scores]
            summary[f"mean_judge_{field}"] = mean(values) if values else None
        summaries[key] = summary
    return {
        "dataset": str(path),
        "examples": len(scenarios),
        "repetitions": repetitions,
        "executions": total,
        "targets": summaries,
        "scenarios": scenario_reports,
    }


def _normalize_eval_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    without_marks = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(re.sub(r"[^\w%]+", " ", without_marks).split())
