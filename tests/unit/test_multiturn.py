from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from threading import Barrier
from typing import Any

from advanced_rag.comparison import COMPARISON_TARGETS
from advanced_rag.config import Settings
from advanced_rag.models import (
    AnswerWithCitations,
    Citation,
    ComparisonCell,
    ComparisonRequest,
    ComparisonRun,
    ComparisonStatus,
    EvidenceBundle,
    EvidenceSource,
    MultiTurnJudgeReport,
    MultiTurnQuestion,
    MultiTurnScore,
    MultiTurnStep,
)
from advanced_rag.multiturn import (
    MultiTurnComparisonRunner,
    OpenRouterFollowUpGenerator,
    OpenRouterMultiTurnJudge,
)


class _StatefulRunner:
    def __init__(self, framework: Any, barrier: Barrier) -> None:
        self.framework = framework
        self.barrier = barrier
        self.history_lengths: list[int] = []

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        self.history_lengths.append(len(conversation or []))
        self.barrier.wait(timeout=3)
        return AnswerWithCitations(
            answer=f"Resposta para {question}",
            citations=[],
            evidence=EvidenceBundle(trace_id=f"trace-{len(self.history_lengths)}"),
            framework=self.framework,
        )


class _SequentialGenerator:
    def __init__(self) -> None:
        self.observed_turn_counts: list[int] = []

    def generate(
        self,
        *,
        seed_question: str,
        completed_turns: list[MultiTurnStep],
        next_turn: int,
    ) -> MultiTurnQuestion:
        assert seed_question == "Pergunta inicial"
        assert len(completed_turns[-1].comparison.cells) == len(COMPARISON_TARGETS)
        assert all(
            cell.status is ComparisonStatus.SUCCESS for cell in completed_turns[-1].comparison.cells
        )
        self.observed_turn_counts.append(len(completed_turns))
        return MultiTurnQuestion(
            turn=next_turn,
            question=f"E o aspecto {next_turn}?",
            standalone_question=f"Qual é o aspecto {next_turn} do tema inicial?",
            objective=f"Verificar aspecto {next_turn}",
            hallucination_risk="Inventar um detalhe ausente.",
            generated=True,
        )


class _LongitudinalJudge:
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
                    rationale=f"Consistente {label}",
                )
                for label in labels
            ],
            ranking=labels,
            candidate_mapping={
                label: target for label, target in zip(labels, COMPARISON_TARGETS, strict=True)
            },
            winner_label="A",
            summary="Cadeia consistente.",
        )


class _FakeChat:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        return self.responses.pop(0)


def _comparison(question: str, turn: int) -> ComparisonRun:
    sources = [
        EvidenceSource(
            source_id=f"S{index}",
            document_id=f"doc-{index}",
            chunk_id=f"chunk-{index}",
            title=f"Documento oficial {index}",
            official_url=f"https://example.test/doc-{index}",
            content="e" * 1000,
        )
        for index in range(1, 6)
    ]
    cells = [
        ComparisonCell(
            target=target,
            status=ComparisonStatus.SUCCESS,
            answer=AnswerWithCitations(
                answer=(f"Resposta {turn} " + "a" * 2000),
                citations=[
                    Citation(
                        source_id=source.source_id,
                        document_id=source.document_id,
                        chunk_id=source.chunk_id,
                        title=source.title,
                        official_url=source.official_url,
                    )
                    for source in sources
                ],
                evidence=EvidenceBundle(trace_id=f"trace-{turn}", sources=sources),
                framework=target.framework,
            ),
            elapsed_ms=10,
        )
        for target in COMPARISON_TARGETS
    ]
    now = datetime.now(UTC)
    return ComparisonRun(
        run_id=f"run-{turn}",
        question=question,
        started_at=now,
        completed_at=now,
        cells=cells,
    )


def _steps(count: int = 5) -> list[MultiTurnStep]:
    return [
        MultiTurnStep(
            prompt=MultiTurnQuestion(
                turn=turn,
                question=f"Pergunta {turn}",
                standalone_question=f"Pergunta autossuficiente {turn}",
                objective="Verificar contexto.",
                hallucination_risk="Inventar fatos.",
                generated=turn > 1,
            ),
            comparison=_comparison(f"Pergunta {turn}", turn),
        )
        for turn in range(1, count + 1)
    ]


def _follow_up_json(turn: int = 2) -> str:
    return json.dumps(
        {
            "question": f"E o indicador {turn}?",
            "standalone_question": f"Qual é o indicador {turn} do tema inicial?",
            "objective": "Verificar continuidade.",
            "hallucination_risk": "Inventar o indicador.",
        }
    )


def _judge_json(labels: list[str]) -> str:
    return json.dumps(
        {
            "scores": [
                {
                    "label": label,
                    "context_retention": 5,
                    "grounding": 4,
                    "consistency": 4,
                    "citation_quality": 3,
                    "hallucination_control": 5,
                    "hallucination_flags": [],
                    "rationale": f"Avaliação {label}",
                }
                for label in labels
            ],
            "summary": "Avaliação concluída.",
        }
    )


def test_multiturn_runs_five_sequential_turns_with_twelve_reused_runners() -> None:
    barrier = Barrier(len(COMPARISON_TARGETS))
    instances: list[_StatefulRunner] = []

    def factory(target: Any, request: ComparisonRequest) -> _StatefulRunner:
        assert request.question == "Pergunta inicial"
        runner = _StatefulRunner(target.framework, barrier)
        instances.append(runner)
        return runner

    generator = _SequentialGenerator()
    run = MultiTurnComparisonRunner(
        factory,
        follow_up_generator=generator,
        longitudinal_judge=_LongitudinalJudge(),
    ).run(ComparisonRequest(question="Pergunta inicial"))

    assert len(instances) == len(COMPARISON_TARGETS)
    assert len(run.turns) == 5
    assert sum(len(turn.comparison.cells) for turn in run.turns) == 60
    assert generator.observed_turn_counts == [1, 2, 3, 4]
    assert all(instance.history_lengths == [0, 2, 4, 6, 8] for instance in instances)
    assert run.evaluation is not None
    assert run.generation_error is None


def test_follow_up_generator_repairs_json_and_bounds_untrusted_results() -> None:
    chat = _FakeChat(["not-json", _follow_up_json()])
    generator = OpenRouterFollowUpGenerator(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
    )

    question = generator.generate(
        seed_question="Pergunta inicial",
        completed_turns=_steps(1),
        next_turn=2,
    )

    assert question.turn == 2
    assert question.generated is True
    assert len(chat.calls) == 2
    payload = json.loads(str(chat.calls[0]["user"]))
    assert len(payload["latest_results"]) == len(COMPARISON_TARGETS)
    assert len(payload["latest_results"][0]["answer"]) == 1200
    assert "docling-postgres" not in str(chat.calls[0]["user"])


def test_follow_up_generator_rejects_duplicate_question_before_repair() -> None:
    duplicate = json.dumps(
        {
            "question": "Pergunta 1",
            "standalone_question": "Pergunta autossuficiente 1",
            "objective": "Repetir.",
            "hallucination_risk": "Nenhum.",
        }
    )
    chat = _FakeChat([duplicate, _follow_up_json()])
    generator = OpenRouterFollowUpGenerator(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
    )

    question = generator.generate(
        seed_question="Pergunta inicial",
        completed_turns=_steps(1),
        next_turn=2,
    )

    assert question.question == "E o indicador 2?"
    assert len(chat.calls) == 2


def test_multiturn_stops_with_partial_report_when_generation_fails() -> None:
    class _FailingGenerator:
        def generate(self, **kwargs: Any) -> MultiTurnQuestion:
            del kwargs
            raise RuntimeError("generation failed")

    def factory(target: Any, request: ComparisonRequest) -> _StatefulRunner:
        del request
        return _StatefulRunner(target.framework, Barrier(1))

    run = MultiTurnComparisonRunner(
        factory,
        follow_up_generator=_FailingGenerator(),
    ).run(ComparisonRequest(question="Pergunta inicial"))

    assert len(run.turns) == 1
    assert run.generation_error is not None
    assert "generation failed" in run.generation_error


def test_longitudinal_judge_blinds_twelve_targets_and_scores_hallucination_control() -> None:
    labels = [chr(ord("A") + index) for index in range(len(COMPARISON_TARGETS))]
    chat = _FakeChat(["not-json", _judge_json(labels)])
    judge = OpenRouterMultiTurnJudge(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
        randomizer=random.Random(4),
    )

    report = judge.evaluate(_steps())

    payload_text = str(chat.calls[0]["user"])
    assert "google-adk" not in payload_text
    assert "docling-postgres" not in payload_text
    payload = json.loads(payload_text)
    assert all(
        len(turn["evidence"]) == 4
        and turn["evidence_truncated"] is True
        and turn["omitted_citation_ids"] == ["S5"]
        for candidate in payload["candidates"]
        for turn in candidate["turns"]
    )
    assert set(report.candidate_mapping) == set(labels)
    assert len(report.scores) == len(COMPARISON_TARGETS)
    assert len(chat.calls) == 2
    assert report.scores[0].overall == 4.3
    assert report.partial is False
