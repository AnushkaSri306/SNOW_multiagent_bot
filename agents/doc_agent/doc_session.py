"""
agents/doc_agent/doc_session.py

Per-conversation state for the Doc Agent. Keep the store behind a small
interface so in-memory can be swapped for Redis/DB without touching doc_main.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

SessionStatus = Literal["collecting", "facts_complete", "composed", "rendered"]


@dataclass
class DocSession:
    conv_id: str
    status: SessionStatus = "collecting"
    facts: dict[str, Any] = field(default_factory=dict)   # partial facts, grows each round
    raw_text: str = ""                                    # every user message, for exact-value checks
    pending_fields: list[str] = field(default_factory=list)  # fields we last asked about
    stuck_rounds: int = 0                                 # rounds with no progress on missing fields


class SessionStore(Protocol):
    def get(self, conv_id: str) -> DocSession | None: ...
    def save(self, session: DocSession) -> None: ...
    def delete(self, conv_id: str) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, DocSession] = {}

    def get(self, conv_id: str) -> DocSession | None:
        return self._data.get(conv_id)

    def save(self, session: DocSession) -> None:
        self._data[session.conv_id] = session

    def delete(self, conv_id: str) -> None:
        self._data.pop(conv_id, None)


class JsonFileStore:
    """Survives restarts; fine for dev. Swap for Redis before real load."""

    def __init__(self, root: str = "sessions") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, conv_id: str) -> Path:
        safe = "".join(c for c in conv_id if c.isalnum() or c in "-_")
        return self.root / f"{safe}.json"

    def get(self, conv_id: str) -> DocSession | None:
        p = self._path(conv_id)
        return DocSession(**json.loads(p.read_text())) if p.exists() else None

    def save(self, session: DocSession) -> None:
        self._path(session.conv_id).write_text(json.dumps(asdict(session)))

    def delete(self, conv_id: str) -> None:
        self._path(conv_id).unlink(missing_ok=True)