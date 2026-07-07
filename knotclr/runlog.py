"""Minimal local run logging: every run's config, git sha, and metrics
land in runs.sqlite (plan §7)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    started REAL NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    git_sha TEXT,
    config TEXT NOT NULL,
    metrics TEXT
);
"""


def _git_sha(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


class RunLog:
    def __init__(self, kind: str, name: str, config: dict,
                 db_path: str | Path = "runs.sqlite"):
        self.db_path = str(db_path)
        conn = self._conn()
        conn.executescript(_SCHEMA)
        cur = conn.execute(
            "INSERT INTO runs (started, kind, name, git_sha, config) VALUES (?,?,?,?,?)",
            (time.time(), kind, name, _git_sha(Path(".")), json.dumps(config)),
        )
        conn.commit()
        self.run_id = cur.lastrowid
        conn.close()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=60)

    def log_metrics(self, metrics: dict) -> None:
        conn = self._conn()
        conn.execute(
            "UPDATE runs SET metrics = ? WHERE id = ?",
            (json.dumps(metrics), self.run_id),
        )
        conn.commit()
        conn.close()
