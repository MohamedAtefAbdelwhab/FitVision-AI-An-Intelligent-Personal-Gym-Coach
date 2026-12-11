"""Purpose: TEMPORARY SQLite storage for analyses and jobs.

Replace with a PostgreSQL implementation of the same methods when app/db and app/models exist.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import settings

SCHEMA = """CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, exercise_key TEXT NOT NULL,
    status TEXT NOT NULL, video_path TEXT, options TEXT NOT NULL, result TEXT,
    error_code TEXT, created_at REAL NOT NULL, started_at REAL, completed_at REAL)"""


class SqliteAnalysisStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path(settings.upload_temp_dir).parent / "analysis_dev.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run(SCHEMA)

    def _run(self, sql: str, args: tuple = ()) -> tuple[list[dict[str, Any]], int]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            cursor = db.execute(sql, args)
            return [dict(row) for row in cursor.fetchall()], cursor.rowcount

    def create(self, user_id: str, exercise_key: str, video_path: str, options: dict) -> dict:
        analysis_id = uuid4().hex
        self._run("INSERT INTO analyses (id,user_id,exercise_key,status,video_path,options,created_at)"
                  " VALUES (?,?,?,'queued',?,?,?)",
                  (analysis_id, user_id, exercise_key, video_path, json.dumps(options), time.time()))
        return self.get(user_id, analysis_id)

    def save_completed(self, user_id: str, exercise_key: str, options: dict, result: dict) -> str:
        """Store a live set: there is no video and nothing to queue."""
        analysis_id, now = uuid4().hex, time.time()
        self._run("INSERT INTO analyses (id,user_id,exercise_key,status,options,result,created_at,"
                  "completed_at) VALUES (?,?,?,'completed',?,?,?,?)",
                  (analysis_id, user_id, exercise_key, json.dumps(options), json.dumps(result), now, now))
        return analysis_id

    def get(self, user_id: str, analysis_id: str) -> dict | None:
        rows, _ = self._run("SELECT * FROM analyses WHERE id=? AND user_id=?", (analysis_id, user_id))
        return rows[0] if rows else None

    def list(self, user_id: str, limit: int, offset: int, exercise_key: str | None) -> list[dict]:
        rows, _ = self._run(
            "SELECT * FROM analyses WHERE user_id=? AND (? IS NULL OR exercise_key=?)"
            " ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (user_id, exercise_key, exercise_key, limit, offset))
        return rows

    def list_completed_facts(self, user_id: str) -> list[dict[str, Any]]:
        """Return compact dashboard fields from completed analyses owned by one user."""
        rows, _ = self._run(
            "SELECT id, exercise_key, created_at, result FROM analyses "
            "WHERE user_id=? AND status='completed' ORDER BY created_at",
            (user_id,),
        )
        facts = []
        for row in rows:
            result = json.loads(row["result"]) if row["result"] else {}
            facts.append({
                "analysis_id": row["id"],
                "exercise_key": row["exercise_key"],
                "created_at": row["created_at"],
                "total_reps": result.get("total_reps"),
                "overall_score": result.get("overall_score"),
                "mistakes": result.get("mistakes", []),
            })
        return facts

    def delete(self, user_id: str, analysis_id: str) -> dict | None:
        row = self.get(user_id, analysis_id)
        if row:
            self._run("DELETE FROM analyses WHERE id=? AND user_id=?", (analysis_id, user_id))
        return row

    def claim_next(self) -> dict | None:
        """Atomically take the oldest queued job, so two workers never get the same one."""
        rows, _ = self._run(
            "UPDATE analyses SET status='processing', started_at=? WHERE id="
            "(SELECT id FROM analyses WHERE status='queued' ORDER BY created_at LIMIT 1)"
            " RETURNING *", (time.time(),))
        return rows[0] if rows else None

    def complete(self, analysis_id: str, result: dict) -> None:
        self._run("UPDATE analyses SET status='completed', result=?, video_path=NULL, completed_at=?"
                  " WHERE id=?", (json.dumps(result), time.time(), analysis_id))

    def fail(self, analysis_id: str, error_code: str) -> None:
        self._run("UPDATE analyses SET status='failed', error_code=?, video_path=NULL, completed_at=?"
                  " WHERE id=?", (error_code, time.time(), analysis_id))

    def stale(self, older_than_seconds: float) -> list[dict]:
        """Jobs left in 'processing' by a worker that died."""
        rows, _ = self._run("SELECT * FROM analyses WHERE status='processing' AND started_at<?",
                            (time.time() - older_than_seconds,))
        return rows
