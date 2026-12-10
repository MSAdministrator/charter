"""SQLite-backed learned context provider and decision logger.

Stores ``DecisionRecord`` instances with simple keyword-based retrieval.
Implements ``LearnedContextProvider`` and ``DecisionLogger`` protocols so
decisions flow into the learned context store and can be retrieved for
future agent prompts.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from charter.evaluation import EvaluationResult
from charter.models import DecisionRecord

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    record_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    task_id TEXT,
    trace_id TEXT DEFAULT '',
    phase TEXT,
    timestamp TEXT,
    decision TEXT,
    rationale TEXT,
    confidence REAL,
    correction TEXT,
    correction_rationale TEXT,
    reviewed_by TEXT,
    raw_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_decisions_agent ON decisions(agent_id);
CREATE INDEX IF NOT EXISTS idx_decisions_phase ON decisions(phase);
CREATE INDEX IF NOT EXISTS idx_decisions_confidence ON decisions(confidence);

CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts USING fts5(
    decision, rationale, correction, correction_rationale,
    content='decisions',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS decisions_ai AFTER INSERT ON decisions BEGIN
    INSERT INTO decisions_fts(rowid, decision, rationale, correction, correction_rationale)
    VALUES (new.rowid, new.decision, new.rationale, new.correction, new.correction_rationale);
END;

CREATE TRIGGER IF NOT EXISTS decisions_ad AFTER DELETE ON decisions BEGIN
    INSERT INTO decisions_fts(decisions_fts, rowid, decision, rationale, correction, correction_rationale)
    VALUES ('delete', old.rowid, old.decision, old.rationale, old.correction, old.correction_rationale);
END;

CREATE TRIGGER IF NOT EXISTS decisions_au AFTER UPDATE ON decisions BEGIN
    INSERT INTO decisions_fts(decisions_fts, rowid, decision, rationale, correction, correction_rationale)
    VALUES ('delete', old.rowid, old.decision, old.rationale, old.correction, old.correction_rationale);
    INSERT INTO decisions_fts(rowid, decision, rationale, correction, correction_rationale)
    VALUES (new.rowid, new.decision, new.rationale, new.correction, new.correction_rationale);
END;
"""

#: An upsert rather than INSERT OR REPLACE: REPLACE deletes the old row without
#: firing delete triggers (unless recursive_triggers is on), which left stale
#: rows in the full-text index.  The review columns are coalesced: re-logging a
#: run's decisions (a replay, a second ``log_decisions``) must not erase a
#: correction a human has already recorded.
_UPSERT = """
INSERT INTO decisions
(record_id, agent_id, task_id, trace_id, phase, timestamp,
 decision, rationale, confidence, correction,
 correction_rationale, reviewed_by, raw_json)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(record_id) DO UPDATE SET
    agent_id = excluded.agent_id,
    task_id = excluded.task_id,
    trace_id = excluded.trace_id,
    phase = excluded.phase,
    timestamp = excluded.timestamp,
    decision = excluded.decision,
    rationale = excluded.rationale,
    confidence = excluded.confidence,
    correction = COALESCE(excluded.correction, decisions.correction),
    correction_rationale = COALESCE(excluded.correction_rationale, decisions.correction_rationale),
    reviewed_by = COALESCE(excluded.reviewed_by, decisions.reviewed_by),
    raw_json = excluded.raw_json
"""

#: Most terms taken from a query; more add cost without changing the ranking much.
_MAX_QUERY_TERMS = 16


def _fts_query(text: str) -> str:
    """Turn free text into an FTS5 query that cannot be a syntax error.

    Raw text is full of FTS5 syntax -- quotes, colons, hyphens, ``NOT`` -- so
    passing it to ``MATCH`` fails on ordinary input.  Each word is quoted as a
    literal term and the terms are OR-ed, so any shared word can match.
    """
    terms: list[str] = []
    for word in re.findall(r"\w{2,}", text.lower()):
        if word not in terms:
            terms.append(word)
        if len(terms) == _MAX_QUERY_TERMS:
            break
    return " OR ".join(f'"{term}"' for term in terms)


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards so query text matches literally."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SQLiteLearnedProvider:
    """Stores and retrieves decision records for the learning loop.

    Uses SQLite FTS5 for keyword-based semantic retrieval of past
    decisions, corrections, and rationales.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        """Open a decision store, creating its schema if needed.

        Args:
            db_path: SQLite database path; ``":memory:"`` for a temporary store.
        """
        self._db_path = str(db_path)
        # Async methods run their queries in a worker thread so they don't block
        # the event loop; the lock serialises access to the one connection.
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        had_update_trigger = self._has_trigger("decisions_au")
        self._conn.executescript(_SCHEMA)
        if not had_update_trigger:
            # A store created before the update and delete triggers existed may
            # hold stale index rows from replaced records; rebuild it once.
            self._conn.execute("INSERT INTO decisions_fts(decisions_fts) VALUES ('rebuild')")
            self._conn.commit()

    def _has_trigger(self, name: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = ?", (name,)).fetchone()
        return row is not None

    def store_decision(self, record: DecisionRecord) -> None:
        """Persist a single decision record, replacing any with the same id."""
        self.store_decisions([record])

    def store_decisions(self, records: list[DecisionRecord]) -> None:
        """Persist multiple decision records in a single transaction."""
        rows = [
            (
                str(record.record_id),
                record.agent_id,
                str(record.task_id) if record.task_id else None,
                record.trace_id,
                record.phase,
                record.timestamp.isoformat(),
                record.decision,
                record.rationale,
                record.confidence,
                record.correction,
                record.correction_rationale,
                record.reviewed_by,
                record.model_dump_json(),
            )
            for record in records
        ]
        with self._lock, self._conn:
            self._conn.executemany(_UPSERT, rows)

    def log_decision(self, record: DecisionRecord) -> None:
        """DecisionLogger protocol: persist a single decision record."""
        self.store_decision(record)

    def log_evaluation(self, agent_id: str, result: EvaluationResult) -> None:
        """DecisionLogger protocol: log an evaluation result."""
        status = "PASSED" if result.passed else "FAILED"
        logger.info(
            "evaluation_logged",
            extra={
                "agent_id": agent_id,
                "status": status,
                "passed_checks": result.passed_checks,
                "total_checks": result.total_checks,
                "errors": result.errors,
                "warnings": result.warnings,
            },
        )

    async def retrieve_lessons(
        self,
        agent_id: str,
        query: str,
        max_results: int = 5,
    ) -> list[dict[str, Any]]:
        """LearnedContextProvider protocol: retrieve lessons by FTS query.

        Prioritizes corrected decisions (where human feedback exists).  With no
        query, returns the most recent corrections.  Runs in a worker thread so
        a slow query does not block the event loop.
        """
        return await asyncio.to_thread(self._retrieve_lessons, agent_id, query, max_results)

    def _retrieve_lessons(self, agent_id: str, query: str, max_results: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._select_lessons(agent_id, query, max_results)
        return [_lesson(row) for row in rows]

    def _select_lessons(self, agent_id: str, query: str, max_results: int) -> list[sqlite3.Row]:
        if not query:
            return self._conn.execute(
                """
                SELECT * FROM decisions
                WHERE agent_id = ?
                AND correction IS NOT NULL
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (agent_id, max_results),
            ).fetchall()

        fts_query = _fts_query(query)
        if not fts_query:
            return []
        try:
            return self._conn.execute(
                """
                SELECT d.* FROM decisions d
                JOIN decisions_fts fts ON d.rowid = fts.rowid
                WHERE decisions_fts MATCH ?
                AND d.agent_id = ?
                ORDER BY
                    CASE WHEN d.correction IS NOT NULL THEN 0 ELSE 1 END,
                    d.confidence DESC
                LIMIT ?
                """,
                (fts_query, agent_id, max_results),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("learned_store_fts_failed", extra={"error": str(exc)})
            like = f"%{_escape_like(query)}%"
            return self._conn.execute(
                """
                SELECT * FROM decisions
                WHERE agent_id = ?
                AND (decision LIKE ? ESCAPE '\\' OR rationale LIKE ? ESCAPE '\\')
                ORDER BY
                    CASE WHEN correction IS NOT NULL THEN 0 ELSE 1 END,
                    confidence DESC
                LIMIT ?
                """,
                (agent_id, like, like, max_results),
            ).fetchall()

    def get_decision_count(self, agent_id: str | None = None) -> int:
        """Number of stored decisions, for one agent or all of them."""
        if agent_id:
            row = self._conn.execute("SELECT COUNT(*) FROM decisions WHERE agent_id = ?", (agent_id,)).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM decisions").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> SQLiteLearnedProvider:
        """Return the store, for use as a context manager."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the store on leaving the ``with`` block."""
        self.close()


#: Longest any one stored text is rendered into a lesson.  A decision or
#: rationale is model-authored, so it is untrusted content; bounding it keeps a
#: single poisoned record from dominating the prompt.
MAX_LESSON_FIELD_CHARS = 500


def _clip(value: Any) -> str:
    """One line of at most ``MAX_LESSON_FIELD_CHARS``, for prompt rendering."""
    text = " ".join(str(value if value is not None else "").split())
    if len(text) > MAX_LESSON_FIELD_CHARS:
        return text[: MAX_LESSON_FIELD_CHARS - 1] + "\u2026"
    return text


def _lesson(row: sqlite3.Row) -> dict[str, Any]:
    """Shape a stored decision as a lesson for the prompt.

    ``reviewed`` says whether a human corrected the decision.  An uncorrected
    lesson is the model's own past output and is labelled as such when
    rendered, so it is never presented as confirmed knowledge.
    """
    phase, decision = _clip(row["phase"]), _clip(row["decision"])
    lesson: dict[str, Any] = {
        "decision": row["decision"],
        "rationale": row["rationale"],
        "confidence": row["confidence"],
        "phase": row["phase"],
        "reviewed": bool(row["correction"]),
    }
    if row["correction"]:
        lesson["correction"] = row["correction"]
        lesson["correction_rationale"] = row["correction_rationale"]
        lesson["summary"] = (
            f"In phase '{phase}', decided '{decision}' "
            f"but was corrected to '{_clip(row['correction'])}': {_clip(row['correction_rationale'])}"
        )
    else:
        lesson["summary"] = (
            f"In phase '{phase}', decided '{decision}' with confidence {row['confidence']:.2f}: {_clip(row['rationale'])}"
        )
    return lesson
