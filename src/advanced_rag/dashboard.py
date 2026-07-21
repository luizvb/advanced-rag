"""Local Streamlit dashboard for the twelve-way RAG comparison."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import streamlit as st
from pydantic import SecretStr

from advanced_rag.comparison import (
    COMPARISON_FRAMEWORKS,
    COMPARISON_SUITES,
    COMPARISON_TARGETS,
    ComparisonRunner,
    build_comparison_runner,
)
from advanced_rag.config import Settings, get_settings
from advanced_rag.judging import OpenRouterJudge
from advanced_rag.model_comparison import ModelComparisonRunner
from advanced_rag.models import (
    ComparisonCell,
    ComparisonRequest,
    ComparisonRun,
    ComparisonStatus,
    ComparisonTarget,
    FrameworkKind,
    JudgeReport,
    ModelComparisonResult,
    ModelComparisonRun,
    MultiTurnJudgeReport,
    MultiTurnQuestion,
    MultiTurnRun,
    MultiTurnStep,
    RagSuite,
)
from advanced_rag.multiturn import MultiTurnComparisonRunner, build_multiturn_runner

SUITE_LABELS = {
    RagSuite.DOCLING_POSTGRES: "Docling + PostgreSQL/pgvector + Voyage",
    RagSuite.DOCLING_QDRANT: "Docling + Qdrant + Voyage",
    RagSuite.LLAMAPARSE_PINECONE: "LlamaParse + Pinecone + passthrough",
}
FRAMEWORK_LABELS = {
    FrameworkKind.GOOGLE_ADK: "Google ADK",
    FrameworkKind.LLAMA_INDEX: "LlamaIndex",
    FrameworkKind.AGNO: "AGNO Custom",
    FrameworkKind.AGNO_KNOWLEDGE: "AGNO Knowledge",
}


def main() -> None:
    st.set_page_config(
        page_title="Comparador Advanced RAG",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    settings = _settings()
    st.title("Comparador Advanced RAG")
    mode = st.radio(
        "Modo de avaliação",
        ("Pergunta única", "Comparar modelos (até 3)", "Multi-turn (5 turnos)"),
        horizontal=True,
        key="evaluation-mode",
    )
    multi_turn = mode.startswith("Multi-turn")
    model_comparison = mode.startswith("Comparar modelos")
    missing = _missing_requirements(settings, require_chat_model=not model_comparison)
    st.caption(
        "Uma pergunta inicial e quatro continuações adaptativas, avaliadas em doze alvos."
        if multi_turn
        else (
            "A mesma pergunta e matriz 3x4 para cada modelo de geração escolhido."
            if model_comparison
            else "Uma pergunta e doze respostas independentes."
        )
    )
    if missing:
        st.warning(
            "Configure as variáveis abaixo no arquivo .env antes de executar: " + ", ".join(missing)
        )
    if multi_turn:
        st.warning(
            "Esta avaliação executa até 60 respostas de framework, 5 julgamentos por turno, "
            "4 gerações de follow-up e 1 avaliação longitudinal. Ela pode consumir créditos "
            "e levar vários minutos."
        )
    elif model_comparison:
        st.warning(
            "Esta avaliação executa 12 respostas e 1 julgamento por modelo: até 36 respostas e "
            "3 julgamentos. Os modelos são processados em sequência para limitar a concorrência."
        )
        if settings.openrouter_judge_model:
            st.caption(f"Juiz fixo para todos os modelos: {settings.openrouter_judge_model}")

    with st.form("comparison-form"):
        question = st.text_area(
            "Pergunta",
            placeholder="Ex.: Quais etapas de configuração estão documentadas?",
            height=110,
            key="comparison-question",
        )
        selected_models: list[str] = []
        if model_comparison:
            options = _configured_model_options(settings)
            selected_models = st.multiselect(
                "Modelos de geração (1 a 3)",
                options=options,
                default=options[:1],
                max_selections=3,
                accept_new_options=True,
                placeholder="Digite um ID OpenRouter, como provider/model",
                help=(
                    "Você pode escolher sugestões configuradas ou digitar qualquer ID do "
                    "OpenRouter. O modelo do juiz não muda."
                ),
                key="comparison-models",
            )
        submitted = st.form_submit_button(
            (
                "Iniciar cadeia de 5 turnos"
                if multi_turn
                else "Comparar modelos" if model_comparison else "Comparar respostas"
            ),
            type="primary",
            disabled=bool(missing),
            width="stretch",
        )

    if submitted:
        if not question.strip():
            st.error("Digite uma pergunta antes de iniciar a comparação.")
            return
        request = ComparisonRequest(question=question)
        if multi_turn:
            _execute_multiturn(request, settings)
        elif model_comparison:
            if not selected_models:
                st.error("Escolha ao menos um modelo de geração.")
                return
            _execute_model_comparison(request, settings, selected_models)
        else:
            _execute(request, settings)
        return

    state_key = (
        "latest-multiturn-run"
        if multi_turn
        else "latest-model-comparison-run" if model_comparison else "latest-comparison-run"
    )
    latest_payload = st.session_state.get(state_key)
    if isinstance(latest_payload, dict) and multi_turn:
        _render_multiturn_run(MultiTurnRun.model_validate(latest_payload))
    elif isinstance(latest_payload, dict) and model_comparison:
        _render_model_comparison_run(ModelComparisonRun.model_validate(latest_payload))
    elif isinstance(latest_payload, dict):
        _render_completed_run(ComparisonRun.model_validate(latest_payload))
    else:
        st.info(
            "A rodada mais recente aparecerá aqui. Cada execução pode consumir créditos "
            "dos provedores configurados."
        )


def _execute_model_comparison(
    request: ComparisonRequest,
    settings: Settings,
    model_ids: list[str],
) -> None:
    st.subheader("Execução por modelo")
    statuses: dict[int, Any] = {}
    total = len(model_ids)

    def on_model_start(index: int, model_id: str) -> None:
        statuses[index] = st.status(
            f"Modelo {index}/{total}: {model_id} — executando 12 respostas",
            expanded=True,
            state="running",
        )

    def on_model_complete(index: int, result: ModelComparisonResult) -> None:
        succeeded = result.run is not None
        statuses[index].update(
            label=(
                f"Modelo {index}/{total}: {result.model_id} — "
                + ("matriz concluída" if succeeded else "execução indisponível")
            ),
            expanded=False,
            state="complete" if succeeded else "error",
        )
        if result.error:
            statuses[index].write(result.error)

    run = _model_comparison_runner(settings).run(
        request,
        model_ids,
        on_model_start=on_model_start,
        on_model_complete=on_model_complete,
    )
    st.session_state["latest-model-comparison-run"] = run.model_dump(mode="json")
    _render_model_comparison_run(run)


def _execute_multiturn(request: ComparisonRequest, settings: Settings) -> None:
    st.subheader("Execução sequencial")
    statuses: dict[int, Any] = {}
    completed_cells: dict[int, int] = {}

    def on_turn_start(prompt: MultiTurnQuestion) -> None:
        status = st.status(
            f"Turno {prompt.turn} de 5: preparando doze respostas",
            expanded=True,
            state="running",
        )
        status.write(prompt.question)
        statuses[prompt.turn] = status
        completed_cells[prompt.turn] = 0

    def on_cell_complete(turn: int, cell: ComparisonCell) -> None:
        del cell
        completed_cells[turn] += 1
        statuses[turn].update(
            label=(
                f"Turno {turn} de 5: {completed_cells[turn]}/{len(COMPARISON_TARGETS)} "
                "respostas concluídas"
            ),
            state="running",
        )

    def on_turn_complete(step: MultiTurnStep) -> None:
        successes = sum(cell.status is ComparisonStatus.SUCCESS for cell in step.comparison.cells)
        statuses[step.prompt.turn].update(
            label=(
                f"Turno {step.prompt.turn} de 5 concluído: "
                f"{successes}/{len(COMPARISON_TARGETS)} respostas válidas"
            ),
            state="complete" if successes else "error",
            expanded=False,
        )

    run = _multiturn_runner(settings).run(
        request,
        on_turn_start=on_turn_start,
        on_cell_complete=on_cell_complete,
        on_turn_complete=on_turn_complete,
    )
    st.session_state["latest-multiturn-run"] = run.model_dump(mode="json")
    _render_multiturn_run(run)


def _execute(request: ComparisonRequest, settings: Settings) -> None:
    st.subheader("Respostas")
    statuses = _status_matrix()
    judge_status = st.status("Aguardando as doze respostas para julgar", expanded=False)

    def on_complete(cell: ComparisonCell) -> None:
        status = statuses[cell.target.key]
        if cell.status is ComparisonStatus.SUCCESS:
            status.update(label="Resposta concluída", state="complete", expanded=True)
        else:
            status.update(label="Execução com erro", state="error", expanded=True)
        with status:
            _render_cell_body(cell)

    runner = _runner(settings)
    run = runner.run(request, on_complete=on_complete)
    st.session_state["latest-comparison-run"] = run.model_dump(mode="json")
    if run.judge is not None:
        judge_status.update(label="Julgamento concluído", state="complete", expanded=True)
        with judge_status:
            _render_judge(run.judge)
    elif run.judge_error:
        judge_status.update(label="Julgamento indisponível", state="error", expanded=True)
        with judge_status:
            st.error(run.judge_error)
    else:
        judge_status.update(
            label="Julgamento não executado: menos de duas respostas concluídas",
            state="error",
            expanded=True,
        )


def _status_matrix() -> dict[str, Any]:
    statuses: dict[str, Any] = {}
    for suite in COMPARISON_SUITES:
        st.markdown(f"### {SUITE_LABELS[suite]}")
        columns = st.columns(len(COMPARISON_FRAMEWORKS), gap="medium")
        for column, framework in zip(
            columns,
            COMPARISON_FRAMEWORKS,
            strict=True,
        ):
            target = ComparisonTarget(suite=suite, framework=framework)
            with column:
                st.markdown(f"**{FRAMEWORK_LABELS[framework]}**")
                statuses[target.key] = st.status(
                    "Executando retrieval e síntese", expanded=True, state="running"
                )
    return statuses


def _render_completed_run(run: ComparisonRun) -> None:
    st.subheader("Respostas")
    cells = {cell.target.key: cell for cell in run.cells}
    for suite in COMPARISON_SUITES:
        st.markdown(f"### {SUITE_LABELS[suite]}")
        columns = st.columns(len(COMPARISON_FRAMEWORKS), gap="medium")
        for column, framework in zip(
            columns,
            COMPARISON_FRAMEWORKS,
            strict=True,
        ):
            target = ComparisonTarget(suite=suite, framework=framework)
            with column:
                st.markdown(f"**{FRAMEWORK_LABELS[framework]}**")
                cell = cells[target.key]
                state = "complete" if cell.status is ComparisonStatus.SUCCESS else "error"
                label = (
                    "Resposta concluída"
                    if cell.status is ComparisonStatus.SUCCESS
                    else "Execução com erro"
                )
                with st.status(label, state=state, expanded=True):
                    _render_cell_body(cell)
    st.subheader("Julgamento consultivo")
    if run.judge is not None:
        _render_judge(run.judge)
    elif run.judge_error:
        st.error(run.judge_error)
    else:
        st.warning("O juiz precisa de pelo menos duas respostas concluídas.")


def _render_model_comparison_run(run: ModelComparisonRun) -> None:
    st.subheader("Resumo por modelo")
    st.dataframe(
        [_model_summary_row(result) for result in run.results],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "A nota é a média dos alvos avaliados dentro de cada rodada. Cada modelo recebe um "
        "julgamento independente do mesmo supervisor; diferenças pequenas pedem repetição."
    )

    st.subheader("Resultados completos")
    tabs = st.tabs([_short_model_label(result.model_id) for result in run.results])
    for tab, result in zip(tabs, run.results, strict=True):
        with tab:
            st.caption(f"Modelo de geração: {result.model_id}")
            if result.run is not None:
                _render_completed_run(result.run)
            else:
                st.error(result.error or "A execução do modelo falhou sem detalhes.")


def _model_summary_row(result: ModelComparisonResult) -> dict[str, object]:
    if result.run is None:
        return {
            "Modelo": result.model_id,
            "Status": "Erro",
            "Respostas válidas": f"0/{len(COMPARISON_TARGETS)}",
            "Latência média (s)": None,
            "Nota média do juiz": None,
            "Melhor alvo": None,
        }

    successful = [
        cell for cell in result.run.cells if cell.status is ComparisonStatus.SUCCESS
    ]
    latencies = [cell.elapsed_ms for cell in successful if cell.elapsed_ms is not None]
    scores = result.run.judge.scores if result.run.judge is not None else []
    best_target = None
    if scores and result.run.judge is not None:
        best_score = max(scores, key=lambda score: score.overall)
        target = result.run.judge.candidate_mapping[best_score.label]
        best_target = f"{FRAMEWORK_LABELS[target.framework]} | {target.suite.value}"
    return {
        "Modelo": result.model_id,
        "Status": "Concluído" if len(successful) == len(COMPARISON_TARGETS) else "Parcial",
        "Respostas válidas": f"{len(successful)}/{len(COMPARISON_TARGETS)}",
        "Latência média (s)": (
            round(sum(latencies) / len(latencies) / 1000, 2) if latencies else None
        ),
        "Nota média do juiz": (
            round(sum(score.overall for score in scores) / len(scores), 3) if scores else None
        ),
        "Melhor alvo": best_target,
    }


def _short_model_label(model_id: str) -> str:
    return model_id if len(model_id) <= 36 else model_id[:33] + "..."


def _render_multiturn_run(run: MultiTurnRun) -> None:
    st.subheader("Diagnóstico longitudinal")
    completed = len(run.turns)
    st.caption(f"{completed}/{run.intended_turns} turnos concluídos.")
    if run.generation_error:
        st.error("A geração do próximo turno foi interrompida: " + run.generation_error)
    if run.evaluation is not None:
        _render_multiturn_judge(run.evaluation)
    elif run.evaluation_error:
        st.error("A avaliação longitudinal ficou indisponível: " + run.evaluation_error)
    else:
        st.warning("A avaliação longitudinal requer ao menos dois turnos e dois alvos válidos.")

    st.subheader("Turnos")
    for step in run.turns:
        title = f"Turno {step.prompt.turn}: {step.prompt.question}"
        with st.expander(title, expanded=step.prompt.turn == completed):
            _render_multiturn_step(step)


def _render_multiturn_judge(report: MultiTurnJudgeReport) -> None:
    if report.partial:
        st.warning("Avaliação longitudinal parcial: há turnos ou alvos incompletos.")
    if report.is_tie:
        st.info("Resultado longitudinal: empate técnico.")
    elif report.winner_label:
        target = report.candidate_mapping[report.winner_label]
        st.success(
            "Melhor avaliação longitudinal: "
            f"{FRAMEWORK_LABELS[target.framework]} com {SUITE_LABELS[target.suite]}."
        )
    st.write(report.summary)
    rows = []
    for score in report.scores:
        target = report.candidate_mapping[score.label]
        rows.append(
            {
                "Candidato": score.label,
                "Suíte": SUITE_LABELS[target.suite],
                "Framework": FRAMEWORK_LABELS[target.framework],
                "Contexto": score.context_retention,
                "Fundamentação": score.grounding,
                "Consistência": score.consistency,
                "Citações": score.citation_quality,
                "Controle de alucinação": score.hallucination_control,
                "Nota": score.overall,
                "Sinais de alucinação": "; ".join(score.hallucination_flags) or "Nenhum",
                "Justificativa": score.rationale,
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(
        "O supervisor é consultivo. Sinais de alucinação devem ser confirmados nas evidências."
    )


def _render_multiturn_step(step: MultiTurnStep) -> None:
    st.write(f"**Objetivo:** {step.prompt.objective}")
    st.write(f"**Risco testado:** {step.prompt.hallucination_risk}")
    if step.prompt.question != step.prompt.standalone_question:
        st.caption("Pergunta autossuficiente usada pelo juiz")
        st.write(step.prompt.standalone_question)

    scores_by_target: dict[str, float] = {}
    if step.comparison.judge is not None:
        scores_by_target = {
            step.comparison.judge.candidate_mapping[score.label].key: score.overall
            for score in step.comparison.judge.scores
        }
    summary_rows = [
        {
            "Suíte": SUITE_LABELS[cell.target.suite],
            "Framework": FRAMEWORK_LABELS[cell.target.framework],
            "Status": "Concluído" if cell.status is ComparisonStatus.SUCCESS else "Erro",
            "Tempo (s)": round((cell.elapsed_ms or 0) / 1000, 2),
            "Citações": len(cell.answer.citations) if cell.answer else 0,
            "Nota do turno": scores_by_target.get(cell.target.key),
        }
        for cell in step.comparison.cells
    ]
    st.dataframe(summary_rows, width="stretch", hide_index=True)
    tabs = st.tabs(
        [
            f"{FRAMEWORK_LABELS[cell.target.framework]} | {cell.target.suite.value}"
            for cell in step.comparison.cells
        ]
    )
    for tab, cell in zip(tabs, step.comparison.cells, strict=True):
        with tab:
            _render_cell_body(cell)
    if step.comparison.judge is not None:
        with st.expander("Julgamento deste turno"):
            _render_judge(step.comparison.judge)
    elif step.comparison.judge_error:
        st.error(step.comparison.judge_error)


def _render_cell_body(cell: ComparisonCell) -> None:
    if cell.elapsed_ms is not None:
        st.metric("Tempo total", f"{cell.elapsed_ms / 1000:.2f} s")
    if cell.status is ComparisonStatus.ERROR:
        st.error(cell.error or "A execução falhou sem mensagem adicional.")
        return
    if cell.answer is None:
        st.warning("A execução terminou sem resposta.")
        return

    st.markdown(cell.answer.answer)
    degraded = sorted(
        {feature for step in cell.answer.evidence.steps for feature in step.degraded_features}
    )
    if degraded:
        st.warning("Recursos degradados: " + ", ".join(degraded))
    timings = [
        {
            "consulta": step.query,
            "escopo": step.scope.value,
            **step.timings_ms,
        }
        for step in cell.answer.evidence.steps
        if step.timings_ms
    ]
    if timings:
        with st.expander("Tempos de retrieval"):
            st.json(timings)

    sources = {source.source_id: source for source in cell.answer.evidence.sources}
    with st.expander(f"Citações e evidências ({len(cell.answer.citations)})"):
        if not cell.answer.citations:
            st.write("A resposta não apresentou citações válidas.")
        for citation in cell.answer.citations:
            source = sources.get(citation.source_id)
            title = f"{citation.source_id}: {citation.title}"
            with st.expander(title):
                if citation.page is not None:
                    st.write(f"Página: {citation.page}")
                if citation.section:
                    st.write(f"Seção: {citation.section}")
                if citation.official_url and citation.official_url.startswith("https://"):
                    st.link_button("Abrir fonte oficial", citation.official_url)
                if source and source.content:
                    st.text(source.content)


def _render_judge(report: JudgeReport) -> None:
    if report.partial:
        st.warning("Julgamento parcial: uma ou mais respostas não foram concluídas.")
    if report.is_tie:
        st.info("Resultado: empate técnico.")
    elif report.winner_label:
        target = report.candidate_mapping[report.winner_label]
        st.success(
            "Melhor avaliação consultiva: "
            f"{FRAMEWORK_LABELS[target.framework]} com {SUITE_LABELS[target.suite]}."
        )
    st.write(report.summary)
    rows = []
    for score in report.scores:
        target = report.candidate_mapping[score.label]
        rows.append(
            {
                "Candidato": score.label,
                "Suíte": SUITE_LABELS[target.suite],
                "Framework": FRAMEWORK_LABELS[target.framework],
                "Fundamentação": score.grounding,
                "Cobertura": score.completeness,
                "Citações": score.citation_quality,
                "Clareza": score.clarity,
                "Nota": score.overall,
                "Justificativa": score.rationale,
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(
        "O juiz usa evidências limitadas e não representa uma fonte independente de verdade."
    )


def _missing_requirements(
    settings: Settings,
    *,
    require_chat_model: bool = True,
) -> list[str]:
    missing = []
    for field, env_name in (
        ("openrouter_api_key", "OPENROUTER_API_KEY"),
        ("voyage_api_key", "VOYAGE_API_KEY"),
        ("pinecone_api_key", "PINECONE_API_KEY"),
    ):
        value = getattr(settings, field)
        if not isinstance(value, SecretStr) or not value.get_secret_value():
            missing.append(env_name)
    if require_chat_model and not settings.openrouter_chat_model:
        missing.append("OPENROUTER_CHAT_MODEL")
    if not settings.openrouter_judge_model:
        missing.append("OPENROUTER_JUDGE_MODEL")
    return missing


def _configured_model_options(settings: Settings) -> list[str]:
    configured = settings.openrouter_comparison_models.replace("\n", ",").split(",")
    candidates = [settings.openrouter_chat_model or "", *configured]
    options: list[str] = []
    for candidate in candidates:
        model_id = candidate.strip()
        if model_id and model_id not in options:
            options.append(model_id)
    return options


def _settings() -> Settings:
    override = st.session_state.get("settings-override")
    return override if isinstance(override, Settings) else get_settings()


def _runner(settings: Settings) -> ComparisonRunner:
    override = st.session_state.get("runner-override")
    if isinstance(override, ComparisonRunner):
        return override
    factory = st.session_state.get("runner-factory-override")
    if callable(factory):
        typed_factory = cast(Callable[[Settings], ComparisonRunner], factory)
        return typed_factory(settings)
    return build_comparison_runner(settings, OpenRouterJudge(settings))


def _multiturn_runner(settings: Settings) -> MultiTurnComparisonRunner:
    override = st.session_state.get("multiturn-runner-override")
    if isinstance(override, MultiTurnComparisonRunner):
        return override
    factory = st.session_state.get("multiturn-runner-factory-override")
    if callable(factory):
        typed_factory = cast(Callable[[Settings], MultiTurnComparisonRunner], factory)
        return typed_factory(settings)
    return build_multiturn_runner(settings)


def _model_comparison_runner(settings: Settings) -> ModelComparisonRunner:
    override = st.session_state.get("model-comparison-runner-override")
    if isinstance(override, ModelComparisonRunner):
        return override
    factory = st.session_state.get("model-comparison-runner-factory-override")
    if callable(factory):
        typed_factory = cast(Callable[[Settings], ModelComparisonRunner], factory)
        return typed_factory(settings)
    return ModelComparisonRunner(
        settings,
        lambda candidate_settings: build_comparison_runner(
            candidate_settings,
            OpenRouterJudge(candidate_settings),
        ),
    )


if __name__ == "__main__":
    main()
