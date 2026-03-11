"""
db/database.py

SQLite database layer for the face authentication system.

Tables:
  users        — registered identity records
  embeddings   — CKKS-encrypted embedding blobs (one or more per user)
  auth_logs    — every authentication attempt with score + decision
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from loguru import logger

from config import DB_PATH


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    created_at  REAL    NOT NULL DEFAULT (unixepoch('now'))
);

CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    ckks_blob   BLOB    NOT NULL,           -- serialised TenSEAL CKKSVector
    sample_tag  TEXT,                       -- optional label e.g. 'frontal_1'
    created_at  REAL    NOT NULL DEFAULT (unixepoch('now'))
);

CREATE TABLE IF NOT EXISTS auth_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    mode            TEXT    NOT NULL,       -- 'verify' | 'identify'
    claimed_user_id INTEGER,                -- NULL for identify mode
    matched_user_id INTEGER,                -- NULL if rejected
    score           REAL    NOT NULL,
    threshold       REAL    NOT NULL,
    accepted        INTEGER NOT NULL,       -- 0 or 1
    timestamp       REAL    NOT NULL DEFAULT (unixepoch('now'))
);

CREATE INDEX IF NOT EXISTS idx_embeddings_user ON embeddings(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_logs_ts    ON auth_logs(timestamp);
"""


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class UserRecord:
    id:         int
    name:       str
    created_at: float


@dataclass
class EmbeddingRecord:
    id:         int
    user_id:    int
    ckks_blob:  bytes
    sample_tag: Optional[str]
    created_at: float


# ── Database class ────────────────────────────────────────────────────────────

class FaceAuthDB:
    """
    SQLite interface for the face authentication system.

    Usage:
        db = FaceAuthDB()          # or FaceAuthDB(path=Path("custom.db"))
        db.init()
        uid = db.add_user("Alice")
        db.add_embedding(uid, ckks_blob)
    """

    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self._conn: Optional[sqlite3.Connection] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def init(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
        logger.info(f"Database initialised at {self.path}")

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path), detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")   # must be set per-connection
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Users ─────────────────────────────────────────────────────────────────

    def add_user(self, name: str) -> int:
        """Insert a new user. Returns assigned user_id."""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (name) VALUES (?)", (name,)
            )
            uid = cur.lastrowid
        logger.info(f"Enrolled user '{name}' → user_id={uid}")
        return uid

    def get_user(self, user_id: int) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        return UserRecord(id=row["id"], name=row["name"], created_at=row["created_at"])

    def get_user_by_name(self, name: str) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            return None
        return UserRecord(id=row["id"], name=row["name"], created_at=row["created_at"])

    def list_users(self) -> List[UserRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id").fetchall()
        return [UserRecord(id=r["id"], name=r["name"], created_at=r["created_at"]) for r in rows]

    def delete_user(self, user_id: int) -> bool:
        """Delete user and all associated embeddings (CASCADE)."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        deleted = cur.rowcount > 0
        if deleted:
            logger.info(f"Deleted user_id={user_id}")
        return deleted

    # ── Embeddings ────────────────────────────────────────────────────────────

    def add_embedding(
        self,
        user_id: int,
        ckks_blob: bytes,
        sample_tag: Optional[str] = None,
    ) -> int:
        """Store an encrypted embedding blob. Returns embedding record id."""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO embeddings (user_id, ckks_blob, sample_tag) VALUES (?, ?, ?)",
                (user_id, ckks_blob, sample_tag),
            )
            eid = cur.lastrowid
        logger.debug(f"Stored encrypted embedding id={eid} for user_id={user_id}")
        return eid

    def get_embeddings_for_user(self, user_id: int) -> List[EmbeddingRecord]:
        """Return all encrypted embeddings for a given user."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM embeddings WHERE user_id = ? ORDER BY id",
                (user_id,),
            ).fetchall()
        return [
            EmbeddingRecord(
                id=r["id"], user_id=r["user_id"],
                ckks_blob=r["ckks_blob"], sample_tag=r["sample_tag"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_all_gallery(self) -> List[Tuple[int, bytes]]:
        """
        Return [(user_id, ckks_blob)] for ALL embeddings in the DB.
        Used for 1:N identification.
        Deduplicates to one (the most recent) embedding per user.
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT e.user_id, e.ckks_blob
                FROM embeddings e
                INNER JOIN (
                    SELECT user_id, MAX(id) AS max_id
                    FROM embeddings
                    GROUP BY user_id
                ) latest ON e.id = latest.max_id
                ORDER BY e.user_id
            """).fetchall()
        return [(r["user_id"], r["ckks_blob"]) for r in rows]

    def get_all_gallery_multi(self) -> dict[int, List[bytes]]:
        """
        Return {user_id: [blob, ...]} with ALL embeddings per user.
        Used for multi-sample fusion identification.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_id, ckks_blob FROM embeddings ORDER BY user_id, id"
            ).fetchall()
        gallery: dict[int, List[bytes]] = {}
        for r in rows:
            gallery.setdefault(r["user_id"], []).append(r["ckks_blob"])
        return gallery

    def count_embeddings_per_user(self) -> List[Tuple[str, int]]:
        """Return [(name, count)] for reporting."""
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT u.name, COUNT(e.id) as cnt
                FROM users u
                LEFT JOIN embeddings e ON e.user_id = u.id
                GROUP BY u.id
                ORDER BY u.id
            """).fetchall()
        return [(r["name"], r["cnt"]) for r in rows]

    # ── Auth logs ─────────────────────────────────────────────────────────────

    def log_attempt(
        self,
        mode: str,
        score: float,
        threshold: float,
        accepted: bool,
        claimed_user_id: Optional[int] = None,
        matched_user_id: Optional[int] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO auth_logs
                   (mode, claimed_user_id, matched_user_id, score, threshold, accepted)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (mode, claimed_user_id, matched_user_id,
                 score, threshold, int(accepted)),
            )

    def get_auth_logs(self, limit: int = 100) -> list:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM auth_logs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._connect() as conn:
            n_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            n_embs  = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            n_logs  = conn.execute("SELECT COUNT(*) FROM auth_logs").fetchone()[0]
        return {
            "users":      n_users,
            "embeddings": n_embs,
            "auth_logs":  n_logs,
            "db_path":    str(self.path),
        }
