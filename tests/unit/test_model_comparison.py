from __future__ import annotations

import pytest

from advanced_rag.comparison import COMPARISON_TARGETS, ComparisonRunner
from advanced_rag.config import Settings
from advanced_rag.model_comparison import ModelComparisonRunner
from advanced_rag.models import (
    AnswerWithCitations,
    ComparisonRequest,
    ComparisonTarget,
    EvidenceBundle,
    FrameworkKind,
)


class _LocalRunner:
    def __init__(self, framework: FrameworkKind, model_id: str) -> None:
        self.framework = framework
        self.model_id = model_id

    def ask(
        self,
        question: str,
        *,
        conversation: list[str] | None = None,
    ) -> AnswerWithCitations:
        del conversation
        return AnswerWithCitations(
            answer=f"{self.model_id}: {question}",
            citations=[],
            evidence=EvidenceBundle(trace_id=self.model_id),
            framework=self.framework,
        )


def test_model_comparison_runs_three_isolated_matrices_in_selected_order() -> None:
    settings = Settings.model_construct(
        openrouter_chat_model="original/model",
        openrouter_judge_model="fixed/judge",
    )
    built: list[tuple[str | None, str | None]] = []
    starts: list[tuple[int, str]] = []
    completions: list[tuple[int, str]] = []

    def runner_factory(model_settings: Settings) -> ComparisonRunner:
        built.append(
            (model_settings.openrouter_chat_model, model_settings.openrouter_judge_model)
        )

        def cell_factory(
            target: ComparisonTarget,
            request: ComparisonRequest,
        ) -> _LocalRunner:
            del request
            return _LocalRunner(target.framework, model_settings.openrouter_chat_model or "")

        return ComparisonRunner(cell_factory, max_workers=1)

    run = ModelComparisonRunner(settings, runner_factory).run(
        ComparisonRequest(question="Qual foi o resultado?"),
        ["model/a", "model/b", "model/c"],
        on_model_start=lambda index, model_id: starts.append((index, model_id)),
        on_model_complete=lambda index, result: completions.append(
            (index, result.model_id)
        ),
    )

    assert [result.model_id for result in run.results] == ["model/a", "model/b", "model/c"]
    assert all(result.run is not None for result in run.results)
    assert all(
        len(result.run.cells) == len(COMPARISON_TARGETS)
        for result in run.results
        if result.run
    )
    assert built == [
        ("model/a", "fixed/judge"),
        ("model/b", "fixed/judge"),
        ("model/c", "fixed/judge"),
    ]
    assert starts == [(1, "model/a"), (2, "model/b"), (3, "model/c")]
    assert completions == starts
    assert settings.openrouter_chat_model == "original/model"


def test_model_comparison_isolates_model_setup_failure() -> None:
    settings = Settings.model_construct(openrouter_chat_model="original/model")

    def runner_factory(model_settings: Settings) -> ComparisonRunner:
        if model_settings.openrouter_chat_model == "model/b":
            raise RuntimeError("provider rejected model")

        def cell_factory(
            target: ComparisonTarget,
            request: ComparisonRequest,
        ) -> _LocalRunner:
            del request
            return _LocalRunner(target.framework, model_settings.openrouter_chat_model or "")

        return ComparisonRunner(cell_factory, max_workers=1)

    run = ModelComparisonRunner(settings, runner_factory).run(
        ComparisonRequest(question="Pergunta"),
        ["model/a", "model/b", "model/c"],
    )

    assert run.results[0].run is not None
    assert run.results[1].run is None
    assert run.results[1].error == "RuntimeError: provider rejected model"
    assert run.results[2].run is not None


@pytest.mark.parametrize(
    "model_ids",
    [
        [],
        ["   "],
        ["model/a", "model/b", "model/c", "model/d"],
        ["model/a", "model/a"],
        ["m" * 201],
    ],
)
def test_model_comparison_rejects_invalid_selection(model_ids: list[str]) -> None:
    runner = ModelComparisonRunner(
        Settings.model_construct(),
        lambda settings: pytest.fail(f"factory should not run: {settings}"),
    )

    with pytest.raises(ValueError):
        runner.run(ComparisonRequest(question="Pergunta"), model_ids)
