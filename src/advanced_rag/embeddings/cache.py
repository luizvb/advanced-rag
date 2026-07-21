"""Small local cache shared by remote embedding providers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import Lock


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.connection = sqlite3.connect(path, timeout=30, check_same_thread=False)
        with self._lock:
            self.connection.execute("PRAGMA busy_timeout = 30000")
            self.connection.execute("PRAGMA journal_mode = WAL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings "
                "(cache_key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.commit()

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT value FROM embeddings WHERE cache_key = ?", (key,)
            ).fetchone()
        return None if row is None else [float(item) for item in json.loads(row[0])]

    def put(self, key: str, value: list[float]) -> None:
        with self._lock:
            self.connection.execute(
                "INSERT OR REPLACE INTO embeddings(cache_key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            self.connection.commit()
