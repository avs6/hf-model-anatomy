# app/cache_registry.py
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

DEFAULT_DB = Path(os.environ.get("HFMA_DB_PATH", ".hfma/hfma.db"))


def _norm_username(u: str) -> str:
    return (u or "").strip().lower()


def _table_cols(con: sqlite3.Connection, table: str) -> List[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table});").fetchall()]


def _ensure_db(db_path: Path = DEFAULT_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        # Base table (older DBs may differ; we patch forward below)
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS model_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id TEXT NOT NULL,
                revision TEXT NOT NULL DEFAULT 'main',
                last_loaded_at TEXT DEFAULT CURRENT_TIMESTAMP,
                username TEXT
            );
            """
        )

        cols = _table_cols(con, "model_cache")

        # Add missing columns safely (SQLite allows NOT NULL only with DEFAULT)
        if "repo_id" not in cols:
            con.execute("ALTER TABLE model_cache ADD COLUMN repo_id TEXT;")
        if "revision" not in cols:
            con.execute("ALTER TABLE model_cache ADD COLUMN revision TEXT NOT NULL DEFAULT 'main';")
        if "last_loaded_at" not in cols:
            con.execute("ALTER TABLE model_cache ADD COLUMN last_loaded_at TEXT;")
        if "username" not in cols:
            con.execute("ALTER TABLE model_cache ADD COLUMN username TEXT;")

        # NEW: local_files (some earlier revisions may already have it as NOT NULL)
        cols = _table_cols(con, "model_cache")
        if "local_files" not in cols:
            con.execute("ALTER TABLE model_cache ADD COLUMN local_files TEXT NOT NULL DEFAULT '{}';")

        # Backfill any NULL/empty local_files (covers DBs where column exists but inserts failed)
        try:
            con.execute(
                """
                UPDATE model_cache
                SET local_files='{}'
                WHERE local_files IS NULL OR TRIM(local_files)='';
                """
            )
        except Exception:
            # If column truly doesn't exist yet, ignore; next run after ALTER will handle it.
            pass

        # Ensure uniqueness for UPSERT
        con.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS ux_model_cache_user_repo_rev
            ON model_cache(username, repo_id, revision);
            """
        )

        con.commit()


def _maybe_backfill_username(con: sqlite3.Connection, username: str) -> None:
    row = con.execute(
        "SELECT COUNT(*) FROM model_cache WHERE username IS NOT NULL AND TRIM(username) <> '';"
    ).fetchone()
    non_null = int(row[0] or 0)
    if non_null == 0:
        con.execute(
            "UPDATE model_cache SET username=? WHERE username IS NULL OR TRIM(username)='';",
            (username,),
        )


@dataclass(frozen=True)
class CachedModel:
    repo_id: str
    revision: str
    last_loaded_at: str


def register_model_cache(
    username: str,
    repo_id: str,
    revision: str,
    db_path: Path = DEFAULT_DB,
    *,
    local_files: Optional[dict] = None,
) -> None:
    _ensure_db(db_path)
    u = _norm_username(username)
    r = (repo_id or "").strip()
    rev = (revision or "").strip() or "main"
    if not u or not r:
        return

    lf_json = json.dumps(local_files or {}, ensure_ascii=False)

    with sqlite3.connect(db_path) as con:
        _maybe_backfill_username(con, u)

        cols = _table_cols(con, "model_cache")
        has_local_files = "local_files" in cols

        if has_local_files:
            con.execute(
                """
                INSERT INTO model_cache(username, repo_id, revision, last_loaded_at, local_files)
                VALUES(?, ?, ?, CURRENT_TIMESTAMP, ?)
                ON CONFLICT(username, repo_id, revision) DO UPDATE SET
                    last_loaded_at=CURRENT_TIMESTAMP,
                    local_files=excluded.local_files;
                """,
                (u, r, rev, lf_json),
            )
        else:
            con.execute(
                """
                INSERT INTO model_cache(username, repo_id, revision, last_loaded_at)
                VALUES(?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(username, repo_id, revision) DO UPDATE SET
                    last_loaded_at=CURRENT_TIMESTAMP;
                """,
                (u, r, rev),
            )

        con.commit()


def list_cached_models(
    username: str,
    limit: int = 50,
    db_path: Path = DEFAULT_DB,
) -> List[CachedModel]:
    _ensure_db(db_path)
    u = _norm_username(username)
    if not u:
        return []

    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        _maybe_backfill_username(con, u)
        rows = con.execute(
            """
            SELECT repo_id, revision, COALESCE(last_loaded_at, '') AS last_loaded_at
            FROM model_cache
            WHERE username=?
            ORDER BY datetime(last_loaded_at) DESC
            LIMIT ?;
            """,
            (u, int(limit)),
        ).fetchall()

    return [
        CachedModel(
            repo_id=str(r["repo_id"]),
            revision=str(r["revision"] or "main"),
            last_loaded_at=str(r["last_loaded_at"] or ""),
        )
        for r in rows
    ]


def get_most_recent_cached_model(username: str, db_path: Path = DEFAULT_DB) -> Optional[CachedModel]:
    items = list_cached_models(username, limit=1, db_path=db_path)
    return items[0] if items else None
