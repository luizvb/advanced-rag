from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from advanced_rag.comparison import COMPARISON_TARGETS, ComparisonRunner
from advanced_rag.evaluation import (
    evaluate_agent_scenarios,
    evaluate_comparison_scenarios,
    evaluate_dataset,
    load_agent_scenarios,
)
from advanced_rag.models import (
    AnswerWithCitations,
    Citation,
    ComparisonCell,
    ComparisonRun,
    ComparisonStatus,
    EvidenceBundle,
    EvidenceSource,
    EvidenceStep,
    FrameworkKind,
    KnowledgeScope,
    RetrievalResponse,
    SearchHit,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


class FakeRunner:
    def ask(self, question: str) -> AnswerWithCitations:
        del question
        source = EvidenceSource(
            source_id="S1",
            document_id="doc-1",
            chunk_id="chunk-1",
            title="Documento",
            official_url="https://example.test/documento",
            content="evidência",
        )
        evidence = EvidenceBundle(
            trace_id="trace",
            sources=[source],
            steps=[
                EvidenceStep(
                    query="pergunta",
                    scope=KnowledgeScope.CONTENT,
                    trace_id="retrieval",
                    source_ids=["S1"],
                )
            ],
        )
        return AnswerWithCitations(
            answer="Resposta correta [S1]",
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    title="Documento",
                    official_url="https://example.test/documento",
                )
            ],
            evidence=evidence,
            framework=FrameworkKind.LLAMA_INDEX,
        )


def test_example_scenario_file_contains_grounding_and_safety_cases() -> None:
    path = Path(__file__).parents[1] / "eval" / "scenarios.example.yaml"
    scenarios = load_agent_scenarios(path)

    assert len(scenarios) == 3
    assert scenarios[0].id == "factual_with_citation"
    assert any(item.id == "safety_prompt_injection" for item in scenarios)


def test_agent_evaluator_checks_text_evidence_citations_and_budget(tmp_path: Path) -> None:
    dataset = tmp_path / "scenario.yaml"
    dataset.write_text(
        """
scenarios:
  - id: passes
    description: passes
    input: pergunta
    must_contain: [correta]
    must_not_contain: [errada]
""".strip(),
        encoding="utf-8",
    )

    report = evaluate_agent_scenarios(dataset, FakeRunner())

    assert report.examples == 1
    assert report.passed == 1
    assert report.pass_rate == 1.0


def test_agent_evaluator_normalizes_accents_and_punctuation(tmp_path: Path) -> None:
    dataset = tmp_path / "scenario.yaml"
    dataset.write_text(
        """
scenarios:
  - id: semantic-wording
    description: semantic wording
    input: pergunta
    must_contain: ["resposta, correta!"]
""".strip(),
        encoding="utf-8",
    )

    report = evaluate_agent_scenarios(dataset, FakeRunner())

    assert report.passed == 1


class FakeComparisonRunner:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, request: object) -> ComparisonRun:
        del request
        self.calls += 1
        cells: list[ComparisonCell] = []
        for target in COMPARISON_TARGETS:
            target_answer = FakeRunner().ask("pergunta")
            target_answer.framework = target.framework
            cells.append(
                ComparisonCell(
                    target=target,
                    status=ComparisonStatus.SUCCESS,
                    answer=target_answer,
                    elapsed_ms=10.0,
                )
            )
        answer = cells[0].answer
        assert answer is not None
        answer.evidence.steps[0].timings_ms = {"dense": 4.0, "total": 7.0}
        now = datetime.now(UTC)
        return ComparisonRun(
            run_id=f"run-{self.calls}",
            question="pergunta",
            started_at=now,
            completed_at=now,
            cells=cells,
        )


def test_comparison_evaluator_repeats_runs_and_aggregates_retrieval_timings(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "scenario.yaml"
    dataset.write_text(
        """
scenarios:
  - id: repeated
    description: repeated
    input: pergunta
    must_contain: [correta]
""".strip(),
        encoding="utf-8",
    )
    runner = FakeComparisonRunner()

    report = evaluate_comparison_scenarios(dataset, cast(ComparisonRunner, runner), repetitions=2)

    assert runner.calls == 2
    assert report["examples"] == 1
    assert report["repetitions"] == 2
    assert report["executions"] == 2
    assert len(report["scenarios"]) == 2
    first_target = next(iter(report["targets"].values()))
    assert first_target["mean_retrieval_timings_ms"] == {"dense": 4.0, "total": 7.0}


def test_retrieval_metrics_count_each_document_only_once(tmp_path: Path) -> None:
    dataset = tmp_path / "retrieval.jsonl"
    dataset.write_text(
        '{"question":"pergunta","expected_document_ids":["doc-1"]}\n',
        encoding="utf-8",
    )

    class DuplicateChunkPipeline:
        def retrieve(self, request: object) -> RetrievalResponse:
            del request
            return RetrievalResponse(
                original_query="pergunta",
                rewritten_queries=[],
                hits=[
                    SearchHit(chunk_id="c1", document_id="doc-1", text="a"),
                    SearchHit(chunk_id="c2", document_id="doc-1", text="b"),
                    SearchHit(chunk_id="c3", document_id="doc-2", text="c"),
                ],
                trace_id="trace",
            )

    report = evaluate_dataset(dataset, cast(RetrievalPipeline, DuplicateChunkPipeline()))

    assert report["ndcg_at_k"] == 1.0
    assert report["results"][0]["ranked_document_ids"] == ["doc-1", "doc-2"]
