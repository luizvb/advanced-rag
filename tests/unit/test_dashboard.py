from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from advanced_rag.comparison import COMPARISON_TARGETS, ComparisonRunner
from advanced_rag.config import Settings
from advanced_rag.model_comparison import ModelComparisonRunner
from advanced_rag.models import (
    AnswerWithCitations,
    ComparisonCell,
    ComparisonRequest,
    ComparisonTarget,
    EvidenceBundle,
    FrameworkKind,
    JudgeReport,
    JudgeScore,
    MultiTurnJudgeReport,
    MultiTurnQuestion,
    MultiTurnScore,
    MultiTurnStep,
)
from advanced_rag.multiturn import MultiTurnComparisonRunner


class _LocalRunner:
    def __init__(self, framework: FrameworkKind) -> None:
        self.framework = framework

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        del conversation
        return AnswerWithCitations(
            answer=f"Resposta para {question}",
            citations=[],
            evidence=EvidenceBundle(trace_id="trace"),
            framework=self.framework,
        )


class _LocalJudge:
    def evaluate(self, question: str, cells: list[ComparisonCell]) -> JudgeReport:
        assert question == "Qual foi o resultado?"
        assert len(cells) == len(COMPARISON_TARGETS)
        labels = [chr(ord("A") + index) for index in range(len(COMPARISON_TARGETS))]
        mapping = {label: target for label, target in zip(labels, COMPARISON_TARGETS, strict=True)}
        return JudgeReport(
            scores=[
                JudgeScore(
                    label=label,
                    grounding=max(0, 5 - index),
                    completeness=max(0, 5 - index),
                    citation_quality=max(0, 5 - index),
                    clarity=max(0, 5 - index),
                    rationale=f"Avaliação {label}",
                )
                for index, label in enumerate(labels)
            ],
            ranking=labels,
            candidate_mapping=mapping,
            winner_label="A",
            summary="Comparação local concluída.",
        )


class _PartialJudge:
    def evaluate(self, question: str, cells: list[ComparisonCell]) -> JudgeReport:
        assert question == "Qual foi o resultado?"
        assert len(cells) == len(COMPARISON_TARGETS) - 1
        labels = [chr(ord("A") + index) for index in range(len(cells))]
        mapping = {label: cell.target for label, cell in zip(labels, cells, strict=True)}
        return JudgeReport(
            scores=[
                JudgeScore(
                    label=label,
                    grounding=4,
                    completeness=4,
                    citation_quality=4,
                    clarity=4,
                    rationale=f"Avaliação parcial {label}",
                )
                for label in labels
            ],
            ranking=labels,
            candidate_mapping=mapping,
            winner_label="A",
            partial=True,
            summary="Comparação parcial concluída.",
        )


class _DashboardFollowUps:
    def generate(
        self,
        *,
        seed_question: str,
        completed_turns: list[MultiTurnStep],
        next_turn: int,
    ) -> MultiTurnQuestion:
        assert seed_question == "Qual foi o resultado?"
        assert len(completed_turns) == next_turn - 1
        return MultiTurnQuestion(
            turn=next_turn,
            question=f"E no contexto {next_turn}?",
            standalone_question=f"Qual foi o resultado no contexto {next_turn}?",
            objective="Testar continuidade.",
            hallucination_risk="Inventar o contexto.",
            generated=True,
        )


class _DashboardLongJudge:
    def evaluate(self, turns: list[MultiTurnStep]) -> MultiTurnJudgeReport:
        assert len(turns) == 5
        labels = [chr(ord("A") + index) for index in range(len(COMPARISON_TARGETS))]
        return MultiTurnJudgeReport(
            scores=[
                MultiTurnScore(
                    label=label,
                    context_retention=5,
                    grounding=5,
                    consistency=5,
                    citation_quality=5,
                    hallucination_control=5,
                    rationale=f"Avaliação longitudinal {label}",
                )
                for label in labels
            ],
            ranking=labels,
            candidate_mapping={
                label: target for label, target in zip(labels, COMPARISON_TARGETS, strict=True)
            },
            winner_label="A",
            summary="Cadeia avaliada.",
        )


def _settings() -> Settings:
    return Settings.model_construct(
        openrouter_api_key=SecretStr("test"),
        voyage_api_key=SecretStr("test"),
        pinecone_api_key=SecretStr("test"),
        openrouter_chat_model="chat/model",
        openrouter_comparison_models="model/a, model/b, model/c",
        openrouter_judge_model="judge/model",
    )


def test_dashboard_submits_one_question_and_renders_twelve_cells_and_judge() -> None:
    dashboard = Path(__file__).parents[2] / "src/advanced_rag/dashboard.py"

    def factory(target: ComparisonTarget, request: ComparisonRequest) -> _LocalRunner:
        del request
        return _LocalRunner(target.framework)

    runner = ComparisonRunner(
        factory,
        judge=_LocalJudge(),
    )
    app = AppTest.from_file(dashboard, default_timeout=30)
    app.session_state["settings-override"] = _settings()
    app.session_state["runner-override"] = runner

    app.run()
    app.text_area(key="comparison-question").input("Qual foi o resultado?")
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert len(app.status) == 13
    assert any("Melhor avaliação consultiva" in item.value for item in app.success)
    rendered = "\n".join(item.value for item in app.markdown)
    assert rendered.count("Resposta para Qual foi o resultado?") == 12


def test_dashboard_preflight_disables_submission_when_configuration_is_missing() -> None:
    dashboard = Path(__file__).parents[2] / "src/advanced_rag/dashboard.py"
    app = AppTest.from_file(dashboard)
    app.session_state["settings-override"] = Settings.model_construct()

    app.run()

    assert not app.exception
    assert app.warning
    assert app.button[0].disabled is True


def test_dashboard_keeps_eleven_answers_when_one_cell_fails_and_judges_partially() -> None:
    dashboard = Path(__file__).parents[2] / "src/advanced_rag/dashboard.py"

    def factory(target: ComparisonTarget, request: ComparisonRequest) -> _LocalRunner:
        del request
        if target == COMPARISON_TARGETS[0]:
            raise RuntimeError("falha isolada")
        return _LocalRunner(target.framework)

    app = AppTest.from_file(dashboard, default_timeout=10)
    app.session_state["settings-override"] = _settings()
    app.session_state["runner-override"] = ComparisonRunner(
        factory,
        judge=_PartialJudge(),
    )

    app.run()
    app.text_area(key="comparison-question").input("Qual foi o resultado?")
    app.button[0].click().run(timeout=10)

    assert not app.exception
    assert len(app.status) == 13
    assert any("falha isolada" in item.value for item in app.error)
    assert any("Julgamento parcial" in item.value for item in app.warning)
    rendered = "\n".join(item.value for item in app.markdown)
    assert rendered.count("Resposta para Qual foi o resultado?") == 11


def test_dashboard_runs_and_renders_five_turn_adaptive_evaluation() -> None:
    dashboard = Path(__file__).parents[2] / "src/advanced_rag/dashboard.py"

    def factory(target: ComparisonTarget, request: ComparisonRequest) -> _LocalRunner:
        del request
        return _LocalRunner(target.framework)

    runner = MultiTurnComparisonRunner(
        factory,
        follow_up_generator=_DashboardFollowUps(),
        longitudinal_judge=_DashboardLongJudge(),
    )
    app = AppTest.from_file(dashboard, default_timeout=20)
    app.session_state["settings-override"] = _settings()
    app.session_state["multiturn-runner-override"] = runner

    app.run()
    app.radio[0].set_value("Multi-turn (5 turnos)").run()
    assert any("60 respostas" in item.value for item in app.warning)
    app.text_area(key="comparison-question").input("Qual foi o resultado?")
    app.button[0].click().run(timeout=20)

    assert not app.exception
    assert len(app.status) == 5
    assert any("Melhor avaliação longitudinal" in item.value for item in app.success)
    assert any("5/5 turnos concluídos" in item.value for item in app.caption)
    rendered = "\n".join(item.value for item in app.markdown)
    assert rendered.count("Resposta para") == 60


def test_dashboard_compares_three_generation_models_with_one_fixed_judge() -> None:
    dashboard = Path(__file__).parents[2] / "src/advanced_rag/dashboard.py"
    settings = _settings()
    built_models: list[tuple[str | None, str | None]] = []

    def model_runner_factory(model_settings: Settings) -> ComparisonRunner:
        built_models.append(
            (model_settings.openrouter_chat_model, model_settings.openrouter_judge_model)
        )

        def cell_factory(
            target: ComparisonTarget,
            request: ComparisonRequest,
        ) -> _LocalRunner:
            del request
            return _LocalRunner(target.framework)

        return ComparisonRunner(cell_factory, judge=_LocalJudge())

    app = AppTest.from_file(dashboard, default_timeout=30)
    app.session_state["settings-override"] = settings
    app.session_state["model-comparison-runner-override"] = ModelComparisonRunner(
        settings,
        model_runner_factory,
    )

    app.run()
    app.radio[0].set_value("Comparar modelos (até 3)").run()
    assert any("até 36 respostas" in item.value for item in app.warning)
    app.multiselect[0].set_value(["model/a", "model/b", "model/c"])
    app.text_area(key="comparison-question").input("Qual foi o resultado?")
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert built_models == [
        ("model/a", "judge/model"),
        ("model/b", "judge/model"),
        ("model/c", "judge/model"),
    ]
    assert any("diferenças pequenas pedem repetição" in item.value for item in app.caption)
    app.run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert rendered.count("Resposta para Qual foi o resultado?") == 36
