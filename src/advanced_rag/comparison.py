"""Concurrent 3x4 comparison orchestration across RAG suites and frameworks."""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from advanced_rag.config import Settings
from advanced_rag.embeddings.openrouter_gemini import OpenRouterEmbeddingProvider
from advanced_rag.frameworks.base import FrameworkRunner
from advanced_rag.jobs.config import load_job_config
from advanced_rag.jobs.factories import build_reranker, resolve_job_settings
from advanced_rag.models import (
    BackendKind,
    ComparisonCell,
    ComparisonRequest,
    ComparisonRun,
    ComparisonStatus,
    ComparisonTarget,
    FrameworkKind,
    JudgeReport,
    ParserKind,
    RagSuite,
    RerankerKind,
)
from advanced_rag.runtime import build_framework, build_retrieval_pipeline, build_store

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SuiteDefinition:
    backend: BackendKind
    parser: ParserKind


SUITE_DEFINITIONS: dict[RagSuite, SuiteDefinition] = {
    RagSuite.DOCLING_POSTGRES: SuiteDefinition(
        backend=BackendKind.POSTGRES,
        parser=ParserKind.DOCLING,
    ),
    RagSuite.LLAMAPARSE_PINECONE: SuiteDefinition(
        backend=BackendKind.PINECONE,
        parser=ParserKind.LLAMA_CLOUD,
    ),
    RagSuite.DOCLING_QDRANT: SuiteDefinition(
        backend=BackendKind.QDRANT,
        parser=ParserKind.DOCLING,
    ),
}

SUITE_JOB_CONFIGS: dict[RagSuite, Path] = {
    RagSuite.DOCLING_POSTGRES: PROJECT_ROOT / "config/jobs/docling-postgres.yaml",
    RagSuite.LLAMAPARSE_PINECONE: PROJECT_ROOT / "config/jobs/llamacloud-pinecone.yaml",
    RagSuite.DOCLING_QDRANT: PROJECT_ROOT / "config/jobs/docling-qdrant.yaml",
}

COMPARISON_SUITES: tuple[RagSuite, ...] = (
    RagSuite.DOCLING_POSTGRES,
    RagSuite.DOCLING_QDRANT,
    RagSuite.LLAMAPARSE_PINECONE,
)

COMPARISON_FRAMEWORKS: tuple[FrameworkKind, ...] = (
    FrameworkKind.GOOGLE_ADK,
    FrameworkKind.LLAMA_INDEX,
    FrameworkKind.AGNO,
    FrameworkKind.AGNO_KNOWLEDGE,
)

COMPARISON_TARGETS: tuple[ComparisonTarget, ...] = tuple(
    ComparisonTarget(suite=suite, framework=framework)
    for suite in COMPARISON_SUITES
    for framework in COMPARISON_FRAMEWORKS
)


class CellFactory(Protocol):
    def __call__(self, target: ComparisonTarget, request: ComparisonRequest) -> FrameworkRunner: ...


class ComparisonJudge(Protocol):
    def evaluate(self, question: str, cells: list[ComparisonCell]) -> JudgeReport: ...


class RuntimeCellFactory:
    """Build fresh framework state while sharing the thread-safe embedding provider."""

    def __init__(
        self,
        settings: Settings,
        *,
        reranker_override: RerankerKind | None = None,
    ) -> None:
        self.settings = settings
        self.reranker_override = reranker_override
        self.embedding_provider = OpenRouterEmbeddingProvider(settings)
        self.suite_configs = {
            suite: load_job_config(path, project_root=PROJECT_ROOT)
            for suite, path in SUITE_JOB_CONFIGS.items()
        }
        self.suite_settings = {
            suite: resolve_job_settings(config, settings)
            for suite, config in self.suite_configs.items()
        }
        self.stores = {
            suite: build_store(SUITE_DEFINITIONS[suite].backend, suite_settings)
            for suite, suite_settings in self.suite_settings.items()
        }
        kinds = {
            self.reranker_override or config.reranker for config in self.suite_configs.values()
        }
        self.rerankers = {kind: build_reranker(kind, settings) for kind in kinds}

    def __call__(self, target: ComparisonTarget, request: ComparisonRequest) -> FrameworkRunner:
        definition = SUITE_DEFINITIONS[target.suite]
        suite_config = self.suite_configs[target.suite]
        suite_settings = self.suite_settings[target.suite]
        default_filters = build_suite_filters(target.suite, request.filters)
        pipeline = build_retrieval_pipeline(
            definition.backend,
            suite_settings,
            default_filters=default_filters,
            default_tenant_id=request.tenant_id,
            embedding_provider=self.embedding_provider,
            reranker=self.rerankers[self.reranker_override or suite_config.reranker],
            store=self.stores[target.suite],
        )
        return build_framework(target.framework, pipeline, suite_settings)


class ComparisonRunner:
    def __init__(
        self,
        cell_factory: CellFactory,
        *,
        judge: ComparisonJudge | None = None,
        max_workers: int = 12,
    ) -> None:
        self.cell_factory = cell_factory
        self.judge = judge
        self.max_workers = max(1, min(max_workers, len(COMPARISON_TARGETS)))

    def run(
        self,
        request: ComparisonRequest,
        on_complete: Callable[[ComparisonCell], None] | None = None,
    ) -> ComparisonRun:
        started_at = datetime.now(UTC)
        completed: dict[str, ComparisonCell] = {}
        with ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="advanced-rag-comparison",
        ) as executor:
            futures = {
                executor.submit(self._run_cell, target, request): target
                for target in COMPARISON_TARGETS
            }
            for future in as_completed(futures):
                cell = future.result()
                completed[cell.target.key] = cell
                if on_complete is not None:
                    on_complete(cell)

        cells = [completed[target.key] for target in COMPARISON_TARGETS]
        judge_report: JudgeReport | None = None
        judge_error: str | None = None
        successful = [cell for cell in cells if cell.status is ComparisonStatus.SUCCESS]
        if self.judge is not None and len(successful) >= 2:
            try:
                judge_report = self.judge.evaluate(request.question, successful)
            except Exception as exc:
                judge_error = sanitize_error(exc)
        return ComparisonRun(
            run_id=uuid4().hex,
            question=request.question,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            cells=cells,
            judge=judge_report,
            judge_error=judge_error,
        )

    def _run_cell(self, target: ComparisonTarget, request: ComparisonRequest) -> ComparisonCell:
        started = perf_counter()
        try:
            runner = self.cell_factory(target, request)
            answer = runner.ask(request.question)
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


def build_comparison_runner(settings: Settings, judge: ComparisonJudge) -> ComparisonRunner:
    return ComparisonRunner(RuntimeCellFactory(settings), judge=judge)


def build_suite_filters(
    suite: RagSuite, request_filters: dict[str, object] | None = None
) -> dict[str, object]:
    suite_filter: dict[str, object] = {
        "field": "parser",
        "op": "eq",
        "value": SUITE_DEFINITIONS[suite].parser.value,
    }
    return {"and": [suite_filter, request_filters]} if request_filters else suite_filter


def sanitize_error(exc: Exception) -> str:
    message = str(exc).replace("\n", " ").strip()
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", message)
    message = re.sub(
        r"(?i)(authorization|api[-_ ]?key|bearer)(\s*[:=]?\s*)\S+",
        r"\1\2[redacted]",
        message,
    )
    return f"{type(exc).__name__}: {message or 'operation failed'}"[:500]


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)
