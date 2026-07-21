import json
import random
from pathlib import Path

from advanced_rag.config import Settings
from advanced_rag.llamaindex_ablation import (
    LLAMAINDEX_VARIANTS,
    AblationCandidate,
    BlindAblationJudge,
    execute_ablation_candidates,
    load_ablation_dataset,
    recommend_ablation_configuration,
)
from advanced_rag.models import (
    AnswerWithCitations,
    Citation,
    EvidenceBundle,
    EvidenceSource,
    FrameworkKind,
    RagSuite,
)


class _FakeRunner:
    def __init__(self, name: str) -> None:
        self.name = name
        self.histories: list[list[str]] = []

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        self.histories.append(list(conversation or []))
        sources = [
            EvidenceSource(
                source_id=f"S{index}",
                document_id=f"doc-{index}",
                title=f"Documento {index}",
                official_url=f"https://example.test/doc-{index}",
                content=f"Evidência {index} para {question}",
            )
            for index in range(1, 6)
        ]
        return AnswerWithCitations(
            answer=f"{self.name}: resposta [S1]",
            citations=[
                Citation(
                    source_id=source.source_id,
                    document_id=source.document_id,
                    title=source.title,
                    official_url=source.official_url,
                )
                for source in sources
            ],
            evidence=EvidenceBundle(trace_id="trace", sources=sources),
            framework=FrameworkKind.LLAMA_INDEX,
        )


class _FakeJudgeChat:
    def __init__(self) -> None:
        self.users: list[str] = []

    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        assert system
        assert temperature == 0.0
        self.users.append(user)
        labels = [candidate["label"] for candidate in json.loads(user)["candidates"]]
        return json.dumps(
            {
                "scores": [
                    {
                        "label": label,
                        "context_retention": 4,
                        "grounding": 4,
                        "consistency": 4,
                        "citation_quality": 4,
                        "hallucination_control": 4,
                        "hallucination_flags": [],
                        "rationale": "ok",
                    }
                    for label in labels
                ],
                "summary": "empate",
            }
        )


def test_execute_ablation_reuses_runners_with_isolated_history() -> None:
    runners = [_FakeRunner(f"runner-{index}") for index in range(2)]
    candidates = [
        AblationCandidate(
            candidate_id=f"candidate-{index}",
            suite=RagSuite.DOCLING_POSTGRES,
            framework=FrameworkKind.LLAMA_INDEX,
            runner=runner,
        )
        for index, runner in enumerate(runners)
    ]

    results = execute_ablation_candidates(
        candidates,
        ["pergunta 1", "pergunta 2", "pergunta 3"],
        max_workers=2,
    )

    assert all(len(turns) == 3 for turns in results.values())
    assert [len(history) for history in runners[0].histories] == [0, 2, 4]
    assert [len(history) for history in runners[1].histories] == [0, 2, 4]
    assert "runner-0" not in runners[1].histories[-1][-1]


def test_blind_ablation_judge_maps_all_candidates() -> None:
    chat = _FakeJudgeChat()
    judge = BlindAblationJudge(
        Settings.model_construct(openrouter_judge_model="judge"),
        chat_client=chat,
    )
    runners = [_FakeRunner(f"runner-{index}") for index in range(3)]
    candidates = [
        AblationCandidate(
            candidate_id=f"candidate-{index}",
            suite=RagSuite.DOCLING_POSTGRES,
            framework=FrameworkKind.LLAMA_INDEX,
            runner=runner,
        )
        for index, runner in enumerate(runners)
    ]
    turns = execute_ablation_candidates(candidates, ["q1", "q2"], max_workers=3)

    report = judge.evaluate(turns, seed=random.Random(7).randint(1, 1000))

    assert set(report["candidate_mapping"].values()) == set(turns)
    assert {score["candidate_id"] for score in report["scores"]} == set(turns)
    assert len(report["ties"]) == 3
    assert report["winner"] is None
    payload = json.loads(chat.users[0])
    assert all(
        len(turn["evidence"]) == 4
        and turn["evidence_truncated"] is True
        and turn["omitted_citation_ids"] == ["S5"]
        for candidate in payload["candidates"]
        for turn in candidate["turns"]
    )


def test_load_ablation_dataset(tmp_path: Path) -> None:
    path = tmp_path / "dataset.yaml"
    path.write_text("name: teste\nquestions: [primeira, segunda]\n", encoding="utf-8")

    dataset = load_ablation_dataset(path)

    assert dataset.name == "teste"
    assert dataset.questions == ["primeira", "segunda"]


def test_recommendation_keeps_current_when_no_variant_passes() -> None:
    aggregates = {}
    for suite in RagSuite:
        for variant in LLAMAINDEX_VARIANTS:
            aggregates[f"{suite.value}/{variant.name}"] = {
                "errors": 0,
                "mean_latency_ms": 1000.0,
                "judge": {
                    "overall_mean": 4.0,
                    "citation_quality_mean": 4.0,
                },
            }

    recommendation = recommend_ablation_configuration(aggregates)

    assert recommendation["decision"] == "keep"
    assert recommendation["selected_variant"] is None
