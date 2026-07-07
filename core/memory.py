"""Short-term conversation memory plus persistent facts.

Conversation turns live in a bounded deque; explicit facts
("remember that my suit is Mark 42") persist to disk as JSON.
"""

import re
from collections import deque
from pathlib import Path

from core.store import load_json, save_json

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEMORY_FILE = DATA_DIR / "memory.json"

_REMEMBER_RE = re.compile(r"remember\s+(?:that\s+)?(.+)", re.IGNORECASE)


class Memory:
    def __init__(self, path: Path = MEMORY_FILE, max_turns: int = 20):
        self.path = path
        self.turns: deque[tuple[str, str]] = deque(maxlen=max_turns)
        payload = load_json(path, {})
        facts = payload.get("facts")
        self.facts: list[str] = (
            [str(f) for f in facts] if isinstance(facts, list) else []
        )

    def _save(self) -> None:
        save_json(self.path, {"facts": self.facts})

    def add_turn(self, role: str, text: str) -> None:
        self.turns.append((role, text))

    def recent_turns(self, n: int = 6) -> list[tuple[str, str]]:
        return list(self.turns)[-n:]

    def remember(self, utterance: str) -> str | None:
        """Extract and store a fact from a 'remember ...' utterance.

        Returns the stored fact, or None if the utterance isn't a
        remember-request.
        """
        match = _REMEMBER_RE.search(utterance)
        if not match:
            return None
        fact = match.group(1).strip().rstrip(".?!")
        # bare "remember that" backtracks the regex into capturing "that"
        if not fact or fact.lower() == "that":
            return None
        self.facts.append(fact)
        self._save()
        return fact

    def recall(self) -> list[str]:
        return list(self.facts)

    def search(self, keyword: str) -> list[str]:
        k = keyword.strip().lower()
        return [f for f in self.facts if k in f.lower()] if k else []

    def forget_matching(self, keyword: str) -> list[str]:
        """Remove facts containing keyword; returns what was removed.

        Only ever called from an explicit forget/delete/remove command —
        memory is never dropped as a side effect.
        """
        k = keyword.strip().lower()
        if not k:
            return []
        removed = [f for f in self.facts if k in f.lower()]
        if removed:
            self.facts = [f for f in self.facts if k not in f.lower()]
            self._save()
        return removed

    def forget_all(self) -> int:
        count = len(self.facts)
        self.facts = []
        self._save()
        return count
