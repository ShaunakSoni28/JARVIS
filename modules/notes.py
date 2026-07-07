"""Notes module — quick local notes with search and summaries.

Storage: data/notes.json. Summaries use the LLM brain when one is
online, and degrade to a plain digest offline.
"""

from datetime import datetime
from pathlib import Path

from core.store import load_json, save_json
from .base import Module, ModuleStatus

NOTES_FILE = Path(__file__).resolve().parent.parent / "data" / "notes.json"


class NotesModule(Module):
    name = "notes"
    description = "local notes (data/notes.json)"

    def __init__(self, path: Path = NOTES_FILE):
        self.path = path
        payload = load_json(path, {})
        items = payload.get("notes")
        self.notes: list[dict] = items if isinstance(items, list) else []

    def _save(self) -> None:
        save_json(self.path, {"notes": self.notes})

    def take(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "Note what precisely, sir?"
        self.notes.append({
            "text": text,
            "created": datetime.now().isoformat(timespec="seconds"),
        })
        self._save()
        return f"Note #{len(self.notes)} taken, sir."

    def _fmt(self, index: int, note: dict) -> str:
        stamp = note.get("created", "")[:16].replace("T", " ")
        return f"  {index}. [{stamp}] {note['text']}"

    def list_notes(self) -> str:
        if not self.notes:
            return "No notes on file, sir."
        lines = ["Your notes, sir:"]
        lines += [self._fmt(i, n) for i, n in enumerate(self.notes, 1)]
        return "\n".join(lines)

    def search(self, keyword: str) -> str:
        k = keyword.strip().lower()
        if not k:
            return "Search the notes for what, sir?"
        hits = [(i, n) for i, n in enumerate(self.notes, 1)
                if k in n["text"].lower()]
        if not hits:
            return f"No notes mention {keyword!r}, sir."
        lines = [f"Notes mentioning {keyword!r}, sir:"]
        lines += [self._fmt(i, n) for i, n in hits]
        return "\n".join(lines)

    def delete(self, number: int) -> str:
        if not 1 <= number <= len(self.notes):
            return (f"There is no note #{number}, sir — say “list notes” "
                    "to see the numbering.")
        note = self.notes.pop(number - 1)
        self._save()
        return f"Note removed, sir: “{note['text']}”."

    def summarize(self, brain=None) -> str:
        if not self.notes:
            return "No notes to summarize, sir."
        corpus = "\n".join(f"- {n['text']}" for n in self.notes[-50:])
        if brain is not None and brain.active.name != "reflex-core":
            try:
                return brain.chat(
                    "Summarize these notes in at most four sentences, "
                    "grouping related items:\n" + corpus
                )
            except Exception:
                pass  # brain hiccup → offline digest below
        recent = [n["text"] for n in self.notes[-3:]]
        lines = [f"I hold {len(self.notes)} notes, sir. The most recent:"]
        lines += [f"  • {text}" for text in recent]
        return "\n".join(lines)

    def status(self) -> ModuleStatus:
        return ModuleStatus(self.name, True, f"{len(self.notes)} notes")
