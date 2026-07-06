"""Short-term conversation memory plus persistent facts.

Conversation turns live in a bounded deque; explicit facts
("remember that my suit is Mark 42") persist to disk as JSON.
"""

import json
import re
from collections import deque
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEMORY_FILE = DATA_DIR / "memory.json"

_REMEMBER_RE = re.compile(r"remember\s+(?:that\s+)?(.+)", re.IGNORECASE)


class Memory:
    def __init__(self, path: Path = MEMORY_FILE, max_turns: int = 20):
        self.path = path
        self.turns: deque[tuple[str, str]] = deque(maxlen=max_turns)
        self.facts: list[str] = []
        self._load()

    def _load(self) -> None:
        # a corrupt or wrong-shaped file must never prevent boot
        self.facts = []
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(payload, dict):
            facts = payload.get("facts")
            if isinstance(facts, list):
                self.facts = [str(f) for f in facts]

    def _save(self) -> None:
        # atomic write: a crash mid-save must not truncate existing memories
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"facts": self.facts}, indent=2))
            tmp.replace(self.path)
        except OSError:
            pass  # memory persistence is best-effort, never fatal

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

    def forget_all(self) -> int:
        count = len(self.facts)
        self.facts = []
        self._save()
        return count
