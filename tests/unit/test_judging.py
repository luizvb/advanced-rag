from __future__ import annotations

import json
import random

from advanced_rag.comparison import COMPARISON_TARGETS
from advanced_rag.config import Settings
from advanced_rag.judging import OpenRouterJudge
from advanced_rag.models import (
    AnswerWithCitations,
    Citation,
    ComparisonCell,
    ComparisonStatus,
    ComparisonTarget,
    EvidenceBundle,
    EvidenceSource,
    FrameworkKind,
    RagSuite,
)


class _FakeChat:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        return self.responses.pop(0)


def _cell(suite: RagSuite, framework: FrameworkKind, text: str) -> ComparisonCell:
    source = EvidenceSource(
        source_id="S1",
        document_id="doc-1",
        chunk_id="chunk-1",
        title="Documento oficial",
        official_url="https://example.test/documento",
        content="Evidência oficial " + ("x" * 2000),
    )
    return ComparisonCell(
        target=ComparisonTarget(suite=suite, framework=framework),
        status=ComparisonStatus.SUCCESS,
        answer=AnswerWithCitations(
            answer=text,
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    title="Documento oficial",
                    official_url="https://example.test/documento",
                )
            ],
            evidence=EvidenceBundle(trace_id="trace", sources=[source]),
            framework=framework,
        ),
        elapsed_ms=10,
    )


def _response(labels: list[str], *, tie: bool = False) -> str:
    scores = []
    for index, label in enumerate(labels):
        value = 4.0 if tie else max(0.0, 5.0 - index)
        scores.append(
            {
                "label": label,
                "grounding": value,
                "completeness": value,
                "citation_quality": value,
                "clarity": value,
                "rationale": f"Avaliação {label}",
            }
        )
    return json.dumps({"scores": scores, "summary": "Comparação concluída."})


def test_judge_blinds_targets_truncates_evidence_and_computes_ranking() -> None:
    chat = _FakeChat([_response(["A", "B"])])
    judge = OpenRouterJudge(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
        randomizer=random.Random(1),
    )
    cells = [
        _cell(RagSuite.DOCLING_POSTGRES, FrameworkKind.GOOGLE_ADK, "Resposta um [S1]"),
        _cell(
            RagSuite.LLAMAPARSE_PINECONE,
            FrameworkKind.LLAMA_INDEX,
            "Resposta dois [S1]",
        ),
    ]

    report = judge.evaluate("pergunta", cells)

    request = str(chat.calls[0]["user"])
    assert "google-adk" not in request
    assert "llama-index" not in request
    assert "docling-postgres" not in request
    assert "llamaparse-pinecone" not in request
    payload = json.loads(request)
    assert len(payload["candidates"][0]["evidence"][0]["content"]) == 1500
    assert report.ranking == ["A", "B"]
    assert report.winner_label == "A"
    assert report.partial is True
    assert report.scores[0].overall == 5.0


def test_judge_declares_close_scores_a_tie() -> None:
    chat = _FakeChat([_response(["A", "B"], tie=True)])
    judge = OpenRouterJudge(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
        randomizer=random.Random(0),
    )

    report = judge.evaluate(
        "pergunta",
        [
            _cell(RagSuite.DOCLING_POSTGRES, FrameworkKind.GOOGLE_ADK, "A [S1]"),
            _cell(RagSuite.DOCLING_POSTGRES, FrameworkKind.LLAMA_INDEX, "B [S1]"),
        ],
    )

    assert report.is_tie is True
    assert report.winner_label is None


def test_judge_retries_once_when_json_is_invalid() -> None:
    chat = _FakeChat(["not-json", _response(["A", "B"])])
    judge = OpenRouterJudge(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
        randomizer=random.Random(0),
    )

    report = judge.evaluate(
        "pergunta",
        [
            _cell(RagSuite.DOCLING_POSTGRES, FrameworkKind.GOOGLE_ADK, "A [S1]"),
            _cell(RagSuite.DOCLING_POSTGRES, FrameworkKind.LLAMA_INDEX, "B [S1]"),
        ],
    )

    assert len(chat.calls) == 2
    assert report.scores


def test_judge_accepts_complete_twelve_candidate_matrix_a_through_l() -> None:
    labels = [chr(ord("A") + index) for index in range(len(COMPARISON_TARGETS))]
    chat = _FakeChat([_response(labels)])
    judge = OpenRouterJudge(
        Settings(openrouter_judge_model="judge/model"),
        chat_client=chat,
        randomizer=random.Random(2),
    )
    cells = [
        _cell(suite, framework, f"Resposta {index} [S1]")
        for index, target in enumerate(COMPARISON_TARGETS)
        for suite, framework in [(target.suite, target.framework)]
    ]

    report = judge.evaluate("pergunta", cells)

    assert set(report.candidate_mapping) == set(labels)
    assert len(report.scores) == len(COMPARISON_TARGETS)
    assert report.partial is False
