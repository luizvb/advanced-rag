"""Canonical, provider-neutral data contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ParserKind(StrEnum):
    DOCLING = "docling"
    LLAMA_CLOUD = "llama-cloud"


class BackendKind(StrEnum):
    POSTGRES = "postgres"
    PINECONE = "pinecone"
    QDRANT = "qdrant"


class EmbeddingKind(StrEnum):
    OPENROUTER_GEMINI = "openrouter-gemini"
    VOYAGE = "voyage"


class ChunkerKind(StrEnum):
    LANGCHAIN_HIERARCHICAL = "langchain-hierarchical"
    LLAMA_INDEX = "llama-index"


class RerankerKind(StrEnum):
    NONE = "none"
    VOYAGE = "voyage"


class FrameworkKind(StrEnum):
    LLAMA_INDEX = "llama-index"
    GOOGLE_ADK = "google-adk"
    AGNO = "agno"
    AGNO_KNOWLEDGE = "agno-knowledge"


class RagSuite(StrEnum):
    DOCLING_POSTGRES = "docling-postgres"
    DOCLING_QDRANT = "docling-qdrant"
    LLAMAPARSE_PINECONE = "llamaparse-pinecone"


class ComparisonStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    ERROR = "error"


class KnowledgeScope(StrEnum):
    DOCUMENTS = "documents"
    CONTENT = "content"


class KnowledgeSort(StrEnum):
    RELEVANCE = "relevance"
    PUBLISHED_DESC = "published_desc"


class ParsedElement(BaseModel):
    kind: str
    text: str
    page: int | None = None
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    document_id: str
    source_path: str
    source_name: str
    checksum: str
    parser: ParserKind
    parser_version: str
    markdown: str
    text: str
    elements: list[ParsedElement] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def persist(self, output_root: Path) -> Path:
        """Persist canonical artifacts beneath a deterministic document directory."""
        output_dir = output_root / self.document_id / self.parser.value
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "document.md").write_text(self.markdown, encoding="utf-8")
        (output_dir / "document.txt").write_text(self.text, encoding="utf-8")
        (output_dir / "metadata.json").write_text(
            self.model_dump_json(indent=2, exclude={"markdown", "text"}), encoding="utf-8"
        )
        return output_dir


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    parent_id: str | None = None
    text: str
    position: int
    page_start: int | None = None
    page_end: int | None = None
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    embedding_model: str | None = None


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    dense_score: float | None = None
    lexical_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    rank: int | None = None


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    filters: dict[str, Any] | None = None
    tenant_id: str | None = None
    conversation: list[str] = Field(default_factory=list)
    dense_top_k: int = Field(default=40, ge=1, le=1000)
    lexical_top_k: int = Field(default=40, ge=1, le=1000)
    fused_top_k: int = Field(default=30, ge=1, le=1000)
    final_top_k: int = Field(default=8, ge=1, le=100)


class RetrievalResponse(BaseModel):
    original_query: str
    rewritten_queries: list[str]
    inferred_filters: dict[str, Any] | None = None
    hits: list[SearchHit]
    trace_id: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    degraded_features: list[str] = Field(default_factory=list)


class KnowledgeDocument(BaseModel):
    source_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    document_type: str = Field(default="other", pattern=r"^[a-z][a-z0-9_]*$")
    published_date: datetime | None = None
    official_url: str = Field(min_length=1)
    document_id: str | None = None
    tenant_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("official_url")
    @classmethod
    def official_url_must_be_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("official_url must use HTTPS")
        return value


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    scope: KnowledgeScope = KnowledgeScope.CONTENT
    filters: dict[str, Any] | None = None
    sort: KnowledgeSort = KnowledgeSort.RELEVANCE
    top_k: int = Field(default=8, ge=1, le=10)


class EvidenceSource(BaseModel):
    source_id: str = Field(pattern=r"^S[1-9]\d*$")
    document_id: str
    chunk_id: str | None = None
    title: str
    document_type: str = "other"
    published_date: datetime | None = None
    official_url: str | None = None
    page: int | None = None
    section: str | None = None
    content: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceStep(BaseModel):
    query: str
    scope: KnowledgeScope
    filters: dict[str, Any] | None = None
    sort: KnowledgeSort = KnowledgeSort.RELEVANCE
    trace_id: str
    source_ids: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    degraded_features: list[str] = Field(default_factory=list)


class EvidenceBundle(BaseModel):
    trace_id: str
    sources: list[EvidenceSource] = Field(default_factory=list)
    steps: list[EvidenceStep] = Field(default_factory=list)


class Citation(BaseModel):
    source_id: str = Field(pattern=r"^S[1-9]\d*$")
    document_id: str
    chunk_id: str | None = None
    title: str
    document_type: str = "other"
    published_date: datetime | None = None
    official_url: str | None = None
    page: int | None = None
    section: str | None = None


class AnswerWithCitations(BaseModel):
    answer: str
    citations: list[Citation]
    evidence: EvidenceBundle
    framework: FrameworkKind

    @field_validator("citations")
    @classmethod
    def citations_must_reference_hits(cls, value: list[Citation]) -> list[Citation]:
        seen = {citation.source_id for citation in value}
        if len(seen) != len(value):
            raise ValueError("duplicate citations are not allowed")
        return value

    @model_validator(mode="after")
    def citations_must_exist_in_evidence(self) -> AnswerWithCitations:
        available = {source.source_id for source in self.evidence.sources}
        unknown = {citation.source_id for citation in self.citations} - available
        if unknown:
            raise ValueError(f"citations reference unknown evidence: {', '.join(sorted(unknown))}")
        return self


class ComparisonRequest(BaseModel):
    question: str = Field(min_length=1)
    filters: dict[str, Any] | None = None
    tenant_id: str | None = None

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be blank")
        return normalized


class ComparisonTarget(BaseModel):
    suite: RagSuite
    framework: FrameworkKind

    @property
    def key(self) -> str:
        return f"{self.suite.value}:{self.framework.value}"


class ComparisonCell(BaseModel):
    target: ComparisonTarget
    status: ComparisonStatus = ComparisonStatus.PENDING
    answer: AnswerWithCitations | None = None
    elapsed_ms: float | None = Field(default=None, ge=0)
    error: str | None = None

    @model_validator(mode="after")
    def terminal_state_is_consistent(self) -> ComparisonCell:
        if self.status is ComparisonStatus.SUCCESS and self.answer is None:
            raise ValueError("successful comparison cells require an answer")
        if self.status is ComparisonStatus.ERROR and not self.error:
            raise ValueError("failed comparison cells require an error")
        if self.answer is not None and self.answer.framework is not self.target.framework:
            raise ValueError("answer framework does not match the comparison target")
        return self


class JudgeScore(BaseModel):
    label: str = Field(pattern=r"^[A-L]$")
    grounding: float = Field(ge=0, le=5)
    completeness: float = Field(ge=0, le=5)
    citation_quality: float = Field(ge=0, le=5)
    clarity: float = Field(ge=0, le=5)
    rationale: str = Field(min_length=1)
    overall: float = Field(default=0, ge=0, le=5)

    @model_validator(mode="after")
    def calculate_overall(self) -> JudgeScore:
        self.overall = round(
            self.grounding * 0.40
            + self.completeness * 0.25
            + self.citation_quality * 0.20
            + self.clarity * 0.15,
            3,
        )
        return self


class JudgeReport(BaseModel):
    scores: list[JudgeScore]
    ranking: list[str]
    candidate_mapping: dict[str, ComparisonTarget]
    winner_label: str | None = None
    is_tie: bool = False
    partial: bool = False
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def labels_are_complete_and_unique(self) -> JudgeReport:
        score_labels = [score.label for score in self.scores]
        expected = set(self.candidate_mapping)
        if len(score_labels) != len(set(score_labels)):
            raise ValueError("judge score labels must be unique")
        if set(score_labels) != expected or set(self.ranking) != expected:
            raise ValueError("judge labels must match the candidate mapping")
        return self


class ComparisonRun(BaseModel):
    run_id: str
    question: str
    started_at: datetime
    completed_at: datetime
    cells: list[ComparisonCell]
    judge: JudgeReport | None = None
    judge_error: str | None = None


class ModelComparisonResult(BaseModel):
    model_id: str = Field(min_length=1, max_length=200)
    run: ComparisonRun | None = None
    error: str | None = None

    @field_validator("model_id")
    @classmethod
    def normalize_model_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("model_id must not be blank")
        return normalized

    @model_validator(mode="after")
    def has_exactly_one_outcome(self) -> ModelComparisonResult:
        if (self.run is None) == (self.error is None):
            raise ValueError("model comparison results require exactly one outcome")
        return self


class ModelComparisonRun(BaseModel):
    run_id: str
    question: str = Field(min_length=1)
    started_at: datetime
    completed_at: datetime
    results: list[ModelComparisonResult] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def model_ids_are_unique(self) -> ModelComparisonRun:
        model_ids = [result.model_id for result in self.results]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("model comparison model IDs must be unique")
        return self


class MultiTurnQuestion(BaseModel):
    turn: int = Field(ge=1, le=5)
    question: str = Field(min_length=1, max_length=2000)
    standalone_question: str = Field(min_length=1, max_length=2000)
    objective: str = Field(min_length=1, max_length=500)
    hallucination_risk: str = Field(min_length=1, max_length=500)
    generated: bool = False


class MultiTurnStep(BaseModel):
    prompt: MultiTurnQuestion
    comparison: ComparisonRun


class MultiTurnScore(BaseModel):
    label: str = Field(pattern=r"^[A-L]$")
    context_retention: float = Field(ge=0, le=5)
    grounding: float = Field(ge=0, le=5)
    consistency: float = Field(ge=0, le=5)
    citation_quality: float = Field(ge=0, le=5)
    hallucination_control: float = Field(ge=0, le=5)
    hallucination_flags: list[str] = Field(default_factory=list, max_length=10)
    rationale: str = Field(min_length=1, max_length=2000)
    overall: float = Field(default=0, ge=0, le=5)

    @model_validator(mode="after")
    def calculate_overall(self) -> MultiTurnScore:
        self.overall = round(
            self.context_retention * 0.20
            + self.grounding * 0.25
            + self.consistency * 0.15
            + self.citation_quality * 0.15
            + self.hallucination_control * 0.25,
            3,
        )
        return self


class MultiTurnJudgeReport(BaseModel):
    scores: list[MultiTurnScore]
    ranking: list[str]
    candidate_mapping: dict[str, ComparisonTarget]
    winner_label: str | None = None
    is_tie: bool = False
    partial: bool = False
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def labels_are_complete_and_unique(self) -> MultiTurnJudgeReport:
        score_labels = [score.label for score in self.scores]
        expected = set(self.candidate_mapping)
        if len(score_labels) != len(set(score_labels)):
            raise ValueError("multi-turn judge score labels must be unique")
        if set(score_labels) != expected or set(self.ranking) != expected:
            raise ValueError("multi-turn judge labels must match the candidate mapping")
        return self


class MultiTurnRun(BaseModel):
    run_id: str
    seed_question: str = Field(min_length=1, max_length=2000)
    started_at: datetime
    completed_at: datetime
    intended_turns: int = Field(default=5, ge=2, le=5)
    turns: list[MultiTurnStep]
    evaluation: MultiTurnJudgeReport | None = None
    generation_error: str | None = None
    evaluation_error: str | None = None
