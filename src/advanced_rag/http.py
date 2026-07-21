"""Shared retry and synchronous rate-limit primitives for paid APIs."""

from __future__ import annotations

from threading import Lock
from time import monotonic, sleep

import httpx


class RetryableHTTPStatus(RuntimeError):
    """An HTTP response that is safe to retry with backoff."""


class RateLimitQueueExceeded(RuntimeError):
    """The local quota wait would exceed the caller's latency budget."""


def raise_for_retryable_status(response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableHTTPStatus(f"retryable upstream response: HTTP {response.status_code}")
    response.raise_for_status()


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.minimum_interval = 1.0 / requests_per_second
        self._lock = Lock()
        self._last_request = 0.0

    def wait(self, *, max_wait_seconds: float | None = None) -> None:
        with self._lock:
            now = monotonic()
            remaining = self.minimum_interval - (now - self._last_request)
            if remaining > 0:
                if max_wait_seconds is not None and remaining > max_wait_seconds:
                    raise RateLimitQueueExceeded(
                        f"rate-limit queue requires {remaining:.3f}s, "
                        f"above {max_wait_seconds:.3f}s budget"
                    )
                sleep(remaining)
            self._last_request = monotonic()
