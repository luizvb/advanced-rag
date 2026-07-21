"""Command-line interface for parsing, ingestion, querying, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from advanced_rag.config import Settings, get_settings
from advanced_rag.embeddings.openrouter_gemini import OpenRouterEmbeddingProvider
from advanced_rag.evaluation import (
    evaluate_agent_scenarios,
    evaluate_comparison_scenarios,
    evaluate_dataset,
)
from advanced_rag.frameworks.base import FrameworkRunner
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.ingestion.chunking import HierarchicalChunker
from advanced_rag.ingestion.pipeline import IngestionPipeline, load_parsed_document
from advanced_rag.jobs.config import IngestionJobConfig, load_job_config
from advanced_rag.jobs.factories import (
    build_embedding_provider,
    build_reranker,
    build_store,
    resolve_job_settings,
)
from advanced_rag.knowledge import KnowledgeManifest, apply_knowledge_metadata
from advanced_rag.llamaindex_ablation import (
    load_ablation_dataset,
    run_llamaindex_ablation,
)
from advanced_rag.models import BackendKind, FrameworkKind, ParserKind, RerankerKind
from advanced_rag.observability import configure_logging
from advanced_rag.parsers.base import DocumentParser
from advanced_rag.retrieval.filtering import OpenRouterMetadataFilterInferer
from advanced_rag.retrieval.pipeline import RetrievalPipeline
from advanced_rag.retrieval.reranking import VoyageReranker
from advanced_rag.retrieval.rewriting import OpenRouterQueryRewriter
from advanced_rag.stores.base import VectorStore

app = typer.Typer(no_args_is_help=True, help="Backend-neutral advanced RAG laboratory.")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@app.command("parse")
def parse_command(
    parser: Annotated[ParserKind, typer.Option("--parser")],
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", exists=True, dir_okay=False)
    ] = None,
) -> None:
    """Parse one document into the canonical on-disk representation."""
    settings = get_settings()
    implementation = _parser(parser, settings)
    document = implementation.parse(input_path)
    if manifest is not None:
        knowledge = KnowledgeManifest.load(manifest).by_source_name(input_path.name)
        document = document.model_copy(
            update={"metadata": apply_knowledge_metadata(document.metadata, knowledge)}
        )
    destination = document.persist(output or settings.parsed_data_dir)
    typer.echo(
        json.dumps(
            {"document_id": document.document_id, "output": str(destination)},
            ensure_ascii=False,
        )
    )


@app.command()
def ingest(
    backend: Annotated[BackendKind, typer.Option("--backend")],
    parsed: Annotated[Path, typer.Option("--parsed", exists=True)],
) -> None:
    """Chunk, embed, and idempotently upsert canonical documents."""
    settings = get_settings()
    store = _store(backend, settings)
    store.ensure_schema()
    pipeline = IngestionPipeline(
        OpenRouterEmbeddingProvider(settings),
        store,
        HierarchicalChunker(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        ),
    )
    reports = [
        pipeline.ingest(load_parsed_document(directory)).model_dump()
        for directory in _canonical_directories(parsed)
    ]
    typer.echo(json.dumps(reports, ensure_ascii=False))


@app.command()
def query(
    framework: Annotated[FrameworkKind, typer.Option("--framework")],
    question: Annotated[str, typer.Option("--question")],
    backend: Annotated[BackendKind | None, typer.Option("--backend")] = None,
    job_config: Annotated[
        Path | None,
        typer.Option("--job-config", exists=True, dir_okay=False),
    ] = None,
    filters: Annotated[str | None, typer.Option("--filters", help="Validated JSON filter")] = None,
    tenant_id: Annotated[str | None, typer.Option("--tenant-id")] = None,
) -> None:
    """Ask through native LlamaIndex, Google ADK, or AGNO orchestration."""
    settings = get_settings()
    profile = _load_job_profile(job_config, backend)
    resolved_backend = profile.backend if profile else (backend or BackendKind.POSTGRES)
    if profile:
        settings = resolve_job_settings(profile, settings)
    parsed_filters = _json_object(filters)
    retrieval = _retrieval_pipeline(
        resolved_backend,
        settings,
        job_config=profile,
        default_filters=parsed_filters,
        default_tenant_id=tenant_id,
    )
    runner = _framework(framework, retrieval, settings)
    typer.echo(runner.ask(question).model_dump_json(indent=2))


@app.command("eval")
def evaluate(
    dataset: Annotated[Path, typer.Option("--dataset", exists=True, dir_okay=False)],
    backend: Annotated[BackendKind | None, typer.Option("--backend")] = None,
    job_config: Annotated[
        Path | None,
        typer.Option("--job-config", exists=True, dir_okay=False),
    ] = None,
    disable_reranker: Annotated[bool, typer.Option("--disable-reranker")] = False,
) -> None:
    """Measure retrieval Recall@K, MRR, and nDCG on a JSONL dataset."""
    settings = get_settings()
    profile = _load_job_profile(job_config, backend)
    resolved_backend = profile.backend if profile else (backend or BackendKind.POSTGRES)
    if profile:
        settings = resolve_job_settings(profile, settings)
    metrics = evaluate_dataset(
        dataset,
        _retrieval_pipeline(
            resolved_backend,
            settings,
            job_config=profile,
            reranker_override=RerankerKind.NONE if disable_reranker else None,
        ),
    )
    typer.echo(json.dumps(metrics, indent=2))


@app.command("eval-agent")
def evaluate_agent(
    dataset: Annotated[Path, typer.Option("--dataset", exists=True, dir_okay=False)],
    framework: Annotated[FrameworkKind, typer.Option("--framework")],
    backend: Annotated[BackendKind | None, typer.Option("--backend")] = None,
    job_config: Annotated[
        Path | None,
        typer.Option("--job-config", exists=True, dir_okay=False),
    ] = None,
) -> None:
    """Run opt-in live behavioral evals; this may call paid model services."""
    settings = get_settings()
    profile = _load_job_profile(job_config, backend)
    resolved_backend = profile.backend if profile else (backend or BackendKind.POSTGRES)
    if profile:
        settings = resolve_job_settings(profile, settings)
    pipeline = _retrieval_pipeline(resolved_backend, settings, job_config=profile)
    report = evaluate_agent_scenarios(dataset, _framework(framework, pipeline, settings))
    typer.echo(report.model_dump_json(indent=2))


@app.command("eval-comparison")
def evaluate_comparison(
    dataset: Annotated[Path, typer.Option("--dataset", exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", dir_okay=False)],
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    max_workers: Annotated[int, typer.Option("--max-workers", min=1, max=12)] = 12,
    repetitions: Annotated[int, typer.Option("--repetitions", min=1, max=20)] = 1,
    disable_reranker: Annotated[bool, typer.Option("--disable-reranker")] = False,
) -> None:
    """Evaluate the complete 3x4 matrix with assertions and a blind judge."""
    from advanced_rag.comparison import ComparisonRunner, RuntimeCellFactory
    from advanced_rag.judging import OpenRouterJudge

    settings = get_settings()
    factory = RuntimeCellFactory(
        settings,
        reranker_override=RerankerKind.NONE if disable_reranker else None,
    )
    runner = ComparisonRunner(
        factory,
        judge=OpenRouterJudge(settings),
        max_workers=max_workers,
    )
    report = evaluate_comparison_scenarios(
        dataset,
        runner,
        limit=limit,
        repetitions=repetitions,
        on_scenario=lambda index, total, scenario: typer.echo(
            f"[{index}/{total}] {scenario.id}", err=True
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report["targets"], ensure_ascii=False, indent=2))


@app.command("eval-llamaindex-ablation")
def evaluate_llamaindex_ablation(
    dataset: Annotated[Path, typer.Option("--dataset", exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", dir_okay=False)],
    max_workers: Annotated[int, typer.Option("--max-workers", min=1, max=12)] = 6,
    judge_repetitions: Annotated[int, typer.Option("--judge-repetitions", min=1, max=10)] = 3,
) -> None:
    """Run the paid controlled LlamaIndex multi-turn ablation."""
    report = run_llamaindex_ablation(
        get_settings(),
        load_ablation_dataset(dataset),
        max_workers=max_workers,
        judge_repetitions=judge_repetitions,
        on_complete=lambda turn, completed, candidate_id, result: typer.echo(
            f"[turn {turn}] [{completed}/12] {candidate_id}: {result.status}", err=True
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report["aggregates"], ensure_ascii=False, indent=2))


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    app()


def _parser(kind: ParserKind, settings: Settings) -> DocumentParser:
    if kind is ParserKind.DOCLING:
        from advanced_rag.parsers.docling_parser import DoclingParser

        return DoclingParser()
    from advanced_rag.parsers.llama_cloud_parser import LlamaCloudParser

    return LlamaCloudParser(settings)


def _store(kind: BackendKind, settings: Settings) -> VectorStore:
    if kind is BackendKind.POSTGRES:
        from advanced_rag.stores.postgres_store import PostgresStore

        return PostgresStore(settings)
    if kind is BackendKind.PINECONE:
        from advanced_rag.stores.pinecone_store import PineconeStore

        return PineconeStore(settings)
    from advanced_rag.stores.qdrant_store import QdrantStore

    return QdrantStore(settings)


def _retrieval_pipeline(
    kind: BackendKind,
    settings: Settings,
    *,
    job_config: IngestionJobConfig | None = None,
    default_filters: dict[str, Any] | None = None,
    default_tenant_id: str | None = None,
    reranker_override: RerankerKind | None = None,
) -> RetrievalPipeline:
    chat = OpenRouterChatClient(settings)
    embedding_provider = (
        build_embedding_provider(job_config.embedding, settings)
        if job_config
        else OpenRouterEmbeddingProvider(settings)
    )
    store = build_store(kind, settings) if job_config else _store(kind, settings)
    if reranker_override is not None:
        reranker = build_reranker(reranker_override, settings)
    else:
        reranker = (
            build_reranker(job_config.reranker, settings)
            if job_config
            else VoyageReranker(settings)
        )
    return RetrievalPipeline(
        embedding_provider=embedding_provider,
        store=store,
        rewriter=OpenRouterQueryRewriter(chat, PROJECT_ROOT / "prompts/rewriting.md"),
        filter_inferer=OpenRouterMetadataFilterInferer(chat, PROJECT_ROOT / "prompts/filtering.md"),
        reranker=reranker,
        rrf_k=settings.rrf_k,
        max_query_rewrites=settings.max_query_rewrites,
        default_filters=default_filters,
        default_tenant_id=default_tenant_id,
        max_chunks_per_document=settings.max_chunks_per_document,
        max_chunks_per_family=settings.max_chunks_per_family,
        parallel_workers=settings.retrieval_parallel_workers,
    )


def _framework(
    kind: FrameworkKind, pipeline: RetrievalPipeline, settings: Settings
) -> FrameworkRunner:
    manifest = KnowledgeManifest.load(settings.knowledge_manifest_path)
    if kind is FrameworkKind.LLAMA_INDEX:
        from advanced_rag.frameworks.llama_index import LlamaIndexRunner

        return LlamaIndexRunner(
            pipeline=pipeline,
            chat_client=OpenRouterChatClient(settings),
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/llama_index.md",
            manifest=manifest,
            max_catalog_documents=settings.llama_index_max_catalog_documents,
            max_content_chunks=settings.llama_index_max_content_chunks,
            context_token_limit=settings.llama_index_context_token_limit,
            num_output=settings.llama_index_num_output,
        )
    if kind is FrameworkKind.AGNO:
        from advanced_rag.frameworks.agno import AgnoRunner

        return AgnoRunner(
            pipeline=pipeline,
            settings=settings,
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/agno.md",
        )
    if kind is FrameworkKind.AGNO_KNOWLEDGE:
        from advanced_rag.frameworks.agno import AgnoKnowledgeRunner

        return AgnoKnowledgeRunner(
            pipeline=pipeline,
            settings=settings,
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/agno.md",
        )
    from advanced_rag.frameworks.google_adk import GoogleADKRunner

    return GoogleADKRunner(
        pipeline=pipeline,
        settings=settings,
        core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
        envelope_prompt_path=PROJECT_ROOT / "prompts/adk_system.md",
        manifest=manifest,
    )


def _canonical_directories(path: Path) -> list[Path]:
    if (path / "metadata.json").is_file():
        return [path]
    directories = sorted(item.parent for item in path.rglob("metadata.json"))
    if not directories:
        raise ValueError(f"no canonical parsed documents found beneath {path}")
    return directories


def _json_object(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise typer.BadParameter("filters must be a JSON object")
    return parsed


def _load_job_profile(path: Path | None, backend: BackendKind | None) -> IngestionJobConfig | None:
    if path is None:
        return None
    profile = load_job_config(path, project_root=PROJECT_ROOT)
    return profile if backend is None else profile.model_copy(update={"backend": backend})


if __name__ == "__main__":
    main()
