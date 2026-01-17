from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

DEFAULT_DB = Path(os.environ.get("HFMA_DB_PATH", ".hfma/hfma.db"))


def _norm_username(u: str) -> str:
    return (u or "").strip().lower()


@dataclass(frozen=True)
class UserRecord:
    username: str
    password_hash: str


def _ensure_db(db_path: Path = DEFAULT_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS hf_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                name TEXT NOT NULL,
                token TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(username, name)
            );
            """
        )
        con.commit()


def has_any_user(db_path: Path = DEFAULT_DB) -> bool:
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as con:
        row = con.execute("SELECT COUNT(*) FROM users;").fetchone()
    return (row[0] or 0) > 0


def get_user(username: str, db_path: Path = DEFAULT_DB) -> Optional[UserRecord]:
    _ensure_db(db_path)
    u = _norm_username(username)
    with sqlite3.connect(db_path) as con:
        row = con.execute(
            "SELECT username, password_hash FROM users WHERE username=?;",
            (u,),
        ).fetchone()
    if not row:
        return None
    return UserRecord(username=row[0], password_hash=row[1])


def create_user(username: str, password_hash: str, db_path: Path = DEFAULT_DB) -> None:
    _ensure_db(db_path)
    u = _norm_username(username)
    with sqlite3.connect(db_path) as con:
        con.execute(
            "INSERT INTO users(username, password_hash) VALUES(?, ?);",
            (u, password_hash),
        )
        con.commit()


# -----------------------------
# HF token vault (multi-token)
# -----------------------------

def list_hf_tokens(username: str, db_path: Path = DEFAULT_DB) -> List[Dict[str, str]]:
    u = _norm_username(username)
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id, name, token FROM hf_tokens WHERE username=? ORDER BY name;",
            (u,),
        ).fetchall()
    return [dict(r) for r in rows]


def upsert_hf_token(username: str, name: str, token: str, db_path: Path = DEFAULT_DB) -> None:
    u = _norm_username(username)
    n = (name or "").strip()
    t = (token or "").strip()
    if not n:
        raise ValueError("Token name is required.")
    if not t:
        raise ValueError("Token value is required.")
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            INSERT INTO hf_tokens(username, name, token)
            VALUES(?, ?, ?)
            ON CONFLICT(username, name) DO UPDATE SET
              token=excluded.token,
              updated_at=CURRENT_TIMESTAMP;
            """,
            (u, n, t),
        )
        con.commit()


def delete_hf_token(username: str, token_id: int, db_path: Path = DEFAULT_DB) -> None:
    u = _norm_username(username)
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as con:
        con.execute(
            "DELETE FROM hf_tokens WHERE username=? AND id=?;",
            (u, int(token_id)),
        )
        con.commit()


def rename_hf_token(username: str, token_id: int, new_name: str, db_path: Path = DEFAULT_DB) -> None:
    u = _norm_username(username)
    n = (new_name or "").strip()
    if not n:
        raise ValueError("New token name is required.")
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            UPDATE hf_tokens
            SET name=?, updated_at=CURRENT_TIMESTAMP
            WHERE username=? AND id=?;
            """,
            (n, u, int(token_id)),
        )
        con.commit()
