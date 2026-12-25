"""Local-first SQLite WAL store for traces, cursors, failure modes, and runs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autoeval.config import db_path
from autoeval.models import (
    CanonicalTrace,
    EvalRunSummary,
    FailureMode,
    ReplaySummary,
    ScanSummary,
)


def _utc_iso(value: datetime) -> str:
    """Normalize timestamps to UTC so stored strings sort chronologically."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT,
    source_platform TEXT NOT NULL,
    created_at TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    can_replay_step INTEGER NOT NULL DEFAULT 0,
    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id);

CREATE TABLE IF NOT EXISTS sync_cursors (
    source TEXT PRIMARY KEY,
    cursor_value TEXT,
    last_synced_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS scans (
    scan_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS failure_modes (
    mode_id TEXT NOT NULL,
    scan_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (scan_id, mode_id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS replay_runs (
    replay_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""


class AutoEvalStore:
    """Thin, deterministic SQLite wrapper for all local autoeval state."""

    def __init__(self, path: Path | None = None, root: Path | None = None) -> None:
        self.path = path or db_path(root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate_failure_modes_pk(conn)

    @staticmethod
    def _migrate_failure_modes_pk(conn: sqlite3.Connection) -> None:
        """Older DBs keyed failure_modes by mode_id alone, so new scans clobbered old ones."""
        pk_cols = [
            row["name"]
            for row in conn.execute("PRAGMA table_info(failure_modes)").fetchall()
            if row["pk"]
        ]
        if pk_cols != ["mode_id"]:
            return
        conn.executescript(
            """
            CREATE TABLE failure_modes_v2 (
                mode_id TEXT NOT NULL,
                scan_id TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (scan_id, mode_id)
            );
            INSERT OR REPLACE INTO failure_modes_v2 (mode_id, scan_id, status, payload_json)
                SELECT mode_id, scan_id, status, payload_json FROM failure_modes;
            DROP TABLE failure_modes;
            ALTER TABLE failure_modes_v2 RENAME TO failure_modes;
            """
        )

    # ---- Traces ----

    def upsert_traces(self, traces: list[CanonicalTrace]) -> tuple[int, int]:
        """Insert or update traces. Returns (inserted_new, updated_existing)."""
        inserted = 0
        updated = 0
        with self._connect() as conn:
            for tr in traces:
                exists = conn.execute(
                    "SELECT 1 FROM traces WHERE trace_id = ?", (tr.trace_id,)
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO traces (
                        trace_id, session_id, source_platform, created_at, imported_at,
                        can_replay_step, pii_redacted_count, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trace_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        source_platform = excluded.source_platform,
                        created_at = excluded.created_at,
                        imported_at = excluded.imported_at,
                        can_replay_step = excluded.can_replay_step,
                        pii_redacted_count = excluded.pii_redacted_count,
                        payload_json = excluded.payload_json
                    """,
                    (
                        tr.trace_id,
                        tr.session_id,
                        tr.lineage.source_platform,
                        _utc_iso(tr.created_at),
                        _utc_iso(tr.imported_at),
                        1 if tr.capabilities.can_replay_step else 0,
                        tr.pii_redacted_count,
                        tr.model_dump_json(),
                    ),
                )
                if exists:
                    updated += 1
                else:
                    inserted += 1
        return inserted, updated

    def get_trace(self, trace_id: str) -> CanonicalTrace | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        if not row:
            return None
        return CanonicalTrace.model_validate_json(row["payload_json"])

    def list_traces(
        self,
        limit: int | None = None,
        source_platform: str | None = None,
        replay_only: bool = False,
    ) -> list[CanonicalTrace]:
        clauses: list[str] = []
        params: list[Any] = []
        if source_platform:
            clauses.append("source_platform = ?")
            params.append(source_platform)
        if replay_only:
            clauses.append("can_replay_step = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"SELECT payload_json FROM traces {where} ORDER BY julianday(created_at) DESC {lim}"
        with self._connect() as conn:
            # Parse row by row, so the raw JSON of the whole store is never held at once.
            return [
                CanonicalTrace.model_validate_json(row["payload_json"])
                for row in conn.execute(sql, params)
            ]

    def list_trace_ids(self) -> list[str]:
        """IDs in ``list_traces`` order, without parsing any payload."""
        with self._connect() as conn:
            return [
                row["trace_id"]
                for row in conn.execute(
                    "SELECT trace_id FROM traces ORDER BY julianday(created_at) DESC"
                )
            ]

    def is_demo(self) -> bool:
        with self._connect() as conn:
            sources = {row[0] for row in conn.execute("SELECT DISTINCT source_platform FROM traces")}
        return sources == {"demo"}

    def count_traces(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM traces").fetchone()
        return int(row["c"]) if row else 0

    # ---- Cursors ----

    def get_cursor(self, source: str) -> tuple[str | None, dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT cursor_value, metadata_json FROM sync_cursors WHERE source = ?",
                (source,),
            ).fetchone()
        if not row:
            return None, {}
        return row["cursor_value"], json.loads(row["metadata_json"] or "{}")

    def set_cursor(
        self,
        source: str,
        cursor_value: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_cursors (source, cursor_value, last_synced_at, metadata_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    cursor_value = excluded.cursor_value,
                    last_synced_at = excluded.last_synced_at,
                    metadata_json = excluded.metadata_json
                """,
                (source, cursor_value, now, json.dumps(metadata or {})),
            )

    # ---- Scans & Failure Modes ----

    def save_scan(self, summary: ScanSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO scans (scan_id, created_at, payload_json) VALUES (?, ?, ?)",
                (summary.scan_id, _utc_iso(summary.created_at), summary.model_dump_json()),
            )
            conn.execute("DELETE FROM failure_modes WHERE scan_id = ?", (summary.scan_id,))
            for mode in summary.failure_modes:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO failure_modes (mode_id, scan_id, status, payload_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (mode.mode_id, summary.scan_id, mode.status, mode.model_dump_json()),
                )

    def get_latest_scan(self) -> ScanSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM scans ORDER BY julianday(created_at) DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return ScanSummary.model_validate_json(row["payload_json"])

    def list_failure_modes(self, scan_id: str | None = None) -> list[FailureMode]:
        with self._connect() as conn:
            if scan_id:
                rows = conn.execute(
                    "SELECT payload_json FROM failure_modes WHERE scan_id = ?", (scan_id,)
                ).fetchall()
            else:
                latest = self.get_latest_scan()
                if not latest:
                    return []
                rows = conn.execute(
                    "SELECT payload_json FROM failure_modes WHERE scan_id = ?", (latest.scan_id,)
                ).fetchall()
        return [FailureMode.model_validate_json(r["payload_json"]) for r in rows]

    def update_failure_mode(self, mode: FailureMode, scan_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO failure_modes (mode_id, scan_id, status, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (mode.mode_id, scan_id, mode.status, mode.model_dump_json()),
            )

    # ---- Eval & Replay Runs ----

    def save_eval_run(self, summary: EvalRunSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_runs (run_id, created_at, payload_json) VALUES (?, ?, ?)",
                (summary.run_id, _utc_iso(summary.created_at), summary.model_dump_json()),
            )

    def get_latest_eval_run(self) -> EvalRunSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_runs ORDER BY julianday(created_at) DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return EvalRunSummary.model_validate_json(row["payload_json"])

    def save_replay_run(self, summary: ReplaySummary) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO replay_runs (replay_id, created_at, payload_json) VALUES (?, ?, ?)",
                (summary.replay_id, _utc_iso(summary.created_at), summary.model_dump_json()),
            )

    def get_latest_replay_run(self) -> ReplaySummary | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM replay_runs ORDER BY julianday(created_at) DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return ReplaySummary.model_validate_json(row["payload_json"])
