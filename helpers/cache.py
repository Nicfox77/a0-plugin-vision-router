"""Durable SQLite cache for question-aware vision analyses."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from helpers import files


SCHEMA_VERSION = 1
_INIT_LOCK = threading.Lock()


@dataclass(frozen=True)
class CachedAnalysis:
    cache_key: str
    kind: str
    model_key: str
    image_hashes: tuple[str, ...]
    prompt_hash: str
    analysis: str
    usage: dict[str, Any]
    duration_ms: int
    cost_usd: float
    created_at: str
    owner_message_id: str = ""


class VisionCache:
    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path or default_cache_path())
        self._ensure_schema()

    def get(self, cache_key: str) -> CachedAnalysis | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT cache_key, kind, model_key, image_hashes_json, prompt_hash,
                       analysis, usage_json, duration_ms, cost_usd, created_at
                FROM analyses WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE analyses SET last_used_at = ? WHERE cache_key = ?",
                (_now(), cache_key),
            )
        return _analysis_from_row(row)

    def put(
        self,
        *,
        cache_key: str,
        kind: str,
        model_key: str,
        image_hashes: list[str],
        prompt_hash: str,
        analysis: str,
        usage: dict[str, Any],
        duration_ms: int,
        cost_usd: float,
    ) -> CachedAnalysis:
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO analyses (
                    cache_key, schema_version, kind, model_key,
                    image_hashes_json, prompt_hash, analysis, usage_json,
                    duration_ms, cost_usd, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    analysis = excluded.analysis,
                    usage_json = excluded.usage_json,
                    duration_ms = excluded.duration_ms,
                    cost_usd = excluded.cost_usd,
                    last_used_at = excluded.last_used_at
                """,
                (
                    cache_key,
                    SCHEMA_VERSION,
                    kind,
                    model_key,
                    json.dumps(image_hashes),
                    prompt_hash,
                    analysis,
                    json.dumps(usage, ensure_ascii=False),
                    int(duration_ms or 0),
                    float(cost_usd or 0.0),
                    now,
                    now,
                ),
            )
        result = self.get(cache_key)
        if result is None:
            raise RuntimeError("vision analysis cache write did not persist")
        return result

    def link(
        self,
        *,
        session_id: str,
        message_ids: list[str],
        cache_key: str,
        kind: str,
        owner_message_id: str,
    ) -> None:
        now = _now()
        with self._connect() as connection:
            for message_id in dict.fromkeys(message_ids):
                connection.execute(
                    """
                    INSERT INTO message_links (
                        session_id, message_id, cache_key, kind,
                        owner_message_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, message_id, cache_key) DO UPDATE SET
                        kind = excluded.kind,
                        owner_message_id = excluded.owner_message_id
                    """,
                    (
                        session_id,
                        message_id,
                        cache_key,
                        kind,
                        owner_message_id,
                        now,
                    ),
                )

    def linked(
        self, session_id: str, message_ids: list[str]
    ) -> dict[str, list[CachedAnalysis]]:
        ids = list(dict.fromkeys(str(item) for item in message_ids if str(item)))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        query = f"""
            SELECT l.message_id,
                   l.owner_message_id,
                   a.cache_key, a.kind, a.model_key, a.image_hashes_json,
                   a.prompt_hash, a.analysis, a.usage_json, a.duration_ms,
                   a.cost_usd, a.created_at
            FROM message_links AS l
            JOIN analyses AS a ON a.cache_key = l.cache_key
            WHERE l.session_id = ? AND l.message_id IN ({placeholders})
            ORDER BY l.created_at ASC
        """
        result: dict[str, list[CachedAnalysis]] = {}
        with self._connect() as connection:
            rows = connection.execute(query, (session_id, *ids)).fetchall()
        for row in rows:
            message_id = str(row[0])
            result.setdefault(message_id, []).append(
                _analysis_from_row(row[2:], owner_message_id=str(row[1]))
            )
        return result

    def stats(self) -> dict[str, Any]:
        with self._connect() as connection:
            analysis_count = int(
                connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            )
            link_count = int(
                connection.execute("SELECT COUNT(*) FROM message_links").fetchone()[0]
            )
            calls = connection.execute(
                """
                SELECT COALESCE(SUM(CAST(json_extract(usage_json, '$.calls') AS INTEGER)), 0),
                       COALESCE(SUM(cost_usd), 0)
                FROM analyses
                """
            ).fetchone()
        return {
            "analyses": analysis_count,
            "message_links": link_count,
            "fallback_calls": int(calls[0] or 0),
            "cost_usd": float(calls[1] or 0.0),
            "database_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "path": str(self.path),
        }

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _ensure_schema(self) -> None:
        with _INIT_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS analyses (
                        cache_key TEXT PRIMARY KEY,
                        schema_version INTEGER NOT NULL,
                        kind TEXT NOT NULL,
                        model_key TEXT NOT NULL,
                        image_hashes_json TEXT NOT NULL,
                        prompt_hash TEXT NOT NULL,
                        analysis TEXT NOT NULL,
                        usage_json TEXT NOT NULL,
                        duration_ms INTEGER NOT NULL DEFAULT 0,
                        cost_usd REAL NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        last_used_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_vision_analyses_model
                        ON analyses(model_key, created_at);

                    CREATE TABLE IF NOT EXISTS message_links (
                        session_id TEXT NOT NULL,
                        message_id TEXT NOT NULL,
                        cache_key TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        owner_message_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY(session_id, message_id, cache_key),
                        FOREIGN KEY(cache_key) REFERENCES analyses(cache_key)
                            ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_vision_links_message
                        ON message_links(session_id, message_id);
                    """
                )


def default_cache_path() -> str:
    override = str(os.environ.get("VISION_ROUTER_CACHE_PATH") or "").strip()
    if override:
        return override
    return files.get_abs_path(
        files.USER_DIR,
        "state",
        "vision_router",
        "vision_cache.sqlite3",
    )


def _analysis_from_row(
    row: Any, *, owner_message_id: str = ""
) -> CachedAnalysis:
    return CachedAnalysis(
        cache_key=str(row[0]),
        kind=str(row[1]),
        model_key=str(row[2]),
        image_hashes=tuple(json.loads(row[3]) if row[3] else []),
        prompt_hash=str(row[4]),
        analysis=str(row[5]),
        usage=dict(json.loads(row[6]) if row[6] else {}),
        duration_ms=int(row[7] or 0),
        cost_usd=float(row[8] or 0.0),
        created_at=str(row[9]),
        owner_message_id=owner_message_id,
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
