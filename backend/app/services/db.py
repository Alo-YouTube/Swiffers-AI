"""SQLite persistence for conversations and messages."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    workspace TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER,
    created_at TEXT NOT NULL,
    meta_json TEXT,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ConversationStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(conversations)")}
            if "workspace" not in columns:
                conn.execute("ALTER TABLE conversations ADD COLUMN workspace TEXT")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _clean_workspace(workspace: Optional[str]) -> Optional[str]:
        if workspace is None:
            return None
        clean = str(workspace).strip()
        return clean or None

    def create_conversation(
        self, title: Optional[str] = None, workspace: Optional[str] = None
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()[:120] or "Neue Unterhaltung"
        clean_workspace = self._clean_workspace(workspace)
        now = _now()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO conversations (title, workspace, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (clean_title, clean_workspace, now, now),
            )
            conversation_id = int(cursor.lastrowid)
        return {
            "id": conversation_id,
            "title": clean_title,
            "workspace": clean_workspace,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    def list_conversations(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.workspace, c.created_at, c.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "title": row["title"],
                "workspace": row["workspace"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "message_count": int(row["message_count"]),
            }
            for row in rows
        ]

    def get_conversation(self, conversation_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, workspace, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            messages = conn.execute(
                """
                SELECT id, role, content, token_count, created_at, meta_json
                FROM messages WHERE conversation_id = ? ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return {
            "id": int(row["id"]),
            "title": row["title"],
            "workspace": row["workspace"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": [
                {
                    "id": int(m["id"]),
                    "role": m["role"],
                    "content": m["content"],
                    "token_count": m["token_count"],
                    "created_at": m["created_at"],
                    "meta": json.loads(m["meta_json"]) if m["meta_json"] else None,
                }
                for m in messages
            ],
        }

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        meta: Optional[Dict[str, Any]] = None,
        token_count: Optional[int] = None,
    ) -> Optional[int]:
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"invalid role: {role!r}")
        now = _now()
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                return None
            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, token_count, created_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    token_count,
                    now,
                    json.dumps(meta, ensure_ascii=False) if meta is not None else None,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
            )
            return int(cursor.lastrowid)

    def delete_conversation(self, conversation_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cursor.rowcount > 0

    def rename_conversation(self, conversation_id: int, title: str) -> bool:
        clean_title = title.strip()[:120]
        if not clean_title:
            raise ValueError("title must not be empty")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, _now(), conversation_id),
            )
            return cursor.rowcount > 0

    def set_conversation_workspace(self, conversation_id: int, workspace: Optional[str]) -> bool:
        clean_workspace = self._clean_workspace(workspace)
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET workspace = ?, updated_at = ? WHERE id = ?",
                (clean_workspace, _now(), conversation_id),
            )
            return cursor.rowcount > 0
