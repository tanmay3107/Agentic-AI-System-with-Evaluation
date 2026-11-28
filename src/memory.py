# src/memory.py
from collections import defaultdict


class SessionMemory:
    def __init__(self) -> None:
        self._store: dict[str, list[dict[str, str]]] = defaultdict(list)

    def append(self, session_id: str, role: str, content: str) -> None:
        self._store[session_id].append({"role": role, "content": content})

    def history(self, session_id: str) -> list[dict[str, str]]:
        return list(self._store[session_id])