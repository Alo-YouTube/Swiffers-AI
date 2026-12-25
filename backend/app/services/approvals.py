"""In-memory registry for pending tool approvals (SSE chat <-> HTTP endpoint)."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, Optional


class ApprovalRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: Dict[str, Dict[str, Any]] = {}

    def create(self, tool: str, arguments: Dict[str, Any]) -> str:
        approval_id = uuid.uuid4().hex
        with self._lock:
            self._pending[approval_id] = {
                "tool": tool,
                "arguments": arguments,
                "event": threading.Event(),
                "approved": None,
            }
        return approval_id

    def wait(self, approval_id: str, timeout: float = 180.0) -> Optional[bool]:
        with self._lock:
            entry = self._pending.get(approval_id)
        if entry is None:
            return None
        signaled = entry["event"].wait(timeout)
        with self._lock:
            self._pending.pop(approval_id, None)
        if not signaled:
            return None
        return bool(entry["approved"])

    def resolve(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            entry = self._pending.get(approval_id)
            if entry is None:
                return False
            entry["approved"] = bool(approved)
            entry["event"].set()
            return True

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)
