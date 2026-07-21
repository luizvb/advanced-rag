# Repository guidance

- Source of truth: `README.md`, `config/default.yaml`, and public contracts under
  `src/advanced_rag`.
- Use Python 3.12 and `uv`; add dependencies to the narrowest optional extra.
- Keep prompts and fixtures provider-neutral and free of organization-specific content.
- Never commit secrets, source documents, parsed content, generated manifests, or `.env` files.
- Preserve backend parity through `VectorStore` and framework parity through `FrameworkRunner`.
- Keep external SDK imports lazy so core tests run without optional extras.
- External tests must be opt-in and must not spend API credits implicitly.
- Run `uv run ruff check .`, `uv run pyright`, and `uv run pytest` before handoff.
- Do not publish, push, deploy, or create remotes without explicit authorization.
