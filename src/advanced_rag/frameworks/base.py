"""Public framework contract."""

from typing import Protocol

from advanced_rag.models import AnswerWithCitations


class FrameworkRunner(Protocol):
    def ask(
        self, question: str, *, conversation: list[str] | None = None
    ) -> AnswerWithCitations: ...
