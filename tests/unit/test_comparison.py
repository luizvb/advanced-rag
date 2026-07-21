from __future__ import annotations

from threading import Barrier, get_ident
from typing import Any

from advanced_rag.comparison import (
    COMPARISON_TARGETS,
    ComparisonRunner,
    build_suite_filters,
    sanitize_error,
)
from advanced_rag.models import (
    AnswerWithCitations,
    ComparisonRequest,
    ComparisonStatus,
    EvidenceBundle,
    FrameworkKind,
    ParserKind,
    RagSuite,
)


def _answer(framework: FrameworkKind) -> AnswerWithCitations:
    return AnswerWithCitations(
        answer="Resposta local",
        citations=[],
        evidence=EvidenceBundle(trace_id="trace"),
        framework=framework,
    )


class _BarrierRunner:
    def __init__(self, framework: FrameworkKind, barrier: Barrier) -> None:
        self.framework = framework
        self.barrier = barrier

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        del conversation
        assert question == "pergunta"
        self.barrier.wait(timeout=3)
        return _answer(self.framework)


def test_comparison_runs_twelve_fresh_cells_concurrently_and_callbacks_on_caller() -> None:
    caller_thread = get_ident()
    barrier = Barrier(len(COMPARISON_TARGETS))
    instances: list[_BarrierRunner] = []
    callback_threads: list[int] = []

    def factory(target: Any, request: ComparisonRequest) -> _BarrierRunner:
        assert request.question == "pergunta"
        runner = _BarrierRunner(target.framework, barrier)
        instances.append(runner)
        return runner

    run = ComparisonRunner(factory).run(
        ComparisonRequest(question="pergunta"),
        on_complete=lambda _cell: callback_threads.append(get_ident()),
    )

    assert [cell.target for cell in run.cells] == list(COMPARISON_TARGETS)
    assert all(cell.status is ComparisonStatus.SUCCESS for cell in run.cells)
    assert len({id(instance) for instance in instances}) == len(COMPARISON_TARGETS)
    assert callback_threads == [caller_thread] * len(COMPARISON_TARGETS)


def test_comparison_isolates_cell_failures_and_sanitizes_secrets() -> None:
    def factory(target: Any, request: ComparisonRequest) -> _BarrierRunner:
        del request
        if target.framework is FrameworkKind.GOOGLE_ADK:
            raise RuntimeError("Authorization: Bearer sk-secret-value")
        return _BarrierRunner(target.framework, Barrier(1))

    run = ComparisonRunner(factory).run(ComparisonRequest(question="pergunta"))

    failed = sum(
        target.framework is FrameworkKind.GOOGLE_ADK for target in COMPARISON_TARGETS
    )
    assert sum(cell.status is ComparisonStatus.SUCCESS for cell in run.cells) == (
        len(COMPARISON_TARGETS) - failed
    )
    errors = [cell.error for cell in run.cells if cell.error]
    assert errors
    assert all("sk-secret-value" not in error for error in errors)
    assert all("[redacted]" in error for error in errors)


def test_suite_filters_are_trusted_and_combined_with_request_filters() -> None:
    postgres = build_suite_filters(RagSuite.DOCLING_POSTGRES)
    qdrant = build_suite_filters(RagSuite.DOCLING_QDRANT)
    pinecone = build_suite_filters(
        RagSuite.LLAMAPARSE_PINECONE,
        {"field": "file_year", "op": "eq", "value": 2026},
    )

    assert postgres["value"] == ParserKind.DOCLING.value
    assert qdrant["value"] == ParserKind.DOCLING.value
    assert pinecone == {
        "and": [
            {"field": "parser", "op": "eq", "value": ParserKind.LLAMA_CLOUD.value},
            {"field": "file_year", "op": "eq", "value": 2026},
        ]
    }


def test_sanitize_error_limits_output() -> None:
    message = sanitize_error(ValueError("x" * 1000))

    assert len(message) == 500
    assert message.startswith("ValueError:")
