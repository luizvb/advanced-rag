"""Sequential comparison of up to three generation models over the 3x4 matrix."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from advanced_rag.comparison import ComparisonRunner, sanitize_error
from advanced_rag.config import Settings
from advanced_rag.models import (
    ComparisonRequest,
    ModelComparisonResult,
    ModelComparisonRun,
)


class ModelComparisonRunner:
    """Run each model as an isolated matrix while retaining one fixed judge model."""

    def __init__(
        self,
        settings: Settings,
        runner_factory: Callable[[Settings], ComparisonRunner],
    ) -> None:
        self.settings = settings
        self.runner_factory = runner_factory

    def run(
        self,
        request: ComparisonRequest,
        model_ids: Sequence[str],
        *,
        on_model_start: Callable[[int, str], None] | None = None,
        on_model_complete: Callable[[int, ModelComparisonResult], None] | None = None,
    ) -> ModelComparisonRun:
        selected = _validate_model_ids(model_ids)
        started_at = datetime.now(UTC)
        results: list[ModelComparisonResult] = []
        for index, model_id in enumerate(selected, start=1):
            if on_model_start is not None:
                on_model_start(index, model_id)
            try:
                model_settings = self.settings.model_copy(
                    update={"openrouter_chat_model": model_id}
                )
                comparison = self.runner_factory(model_settings).run(request)
                result = ModelComparisonResult(model_id=model_id, run=comparison)
            except Exception as exc:
                result = ModelComparisonResult(model_id=model_id, error=sanitize_error(exc))
            results.append(result)
            if on_model_complete is not None:
                on_model_complete(index, result)

        return ModelComparisonRun(
            run_id=uuid4().hex,
            question=request.question,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            results=results,
        )


def _validate_model_ids(model_ids: Sequence[str]) -> list[str]:
    selected = [model_id.strip() for model_id in model_ids]
    if not selected:
        raise ValueError("select at least one generation model")
    if len(selected) > 3:
        raise ValueError("select at most three generation models")
    if any(not model_id for model_id in selected):
        raise ValueError("generation model IDs must not be blank")
    if any(len(model_id) > 200 for model_id in selected):
        raise ValueError("generation model IDs must be at most 200 characters")
    if len(selected) != len(set(selected)):
        raise ValueError("generation model IDs must be unique")
    return selected
