"""Tiny JSON persistence shared by memory, tasks, and notes.

Guarantees: atomic writes (a crash mid-save never truncates data) and
shape-tolerant loads (a corrupt or wrong-shaped file degrades to the
default instead of preventing boot).
"""

import json
from pathlib import Path


def load_json(path: Path, default):
    """Load JSON, returning `default` unless the payload has its type."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default
    return payload if isinstance(payload, type(default)) else default


def save_json(path: Path, payload) -> bool:
    """Atomic write via temp-file rename. Best-effort: returns success."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)
        return True
    except OSError:
        return False


def file_health(path: Path) -> str:
    """One-word verdict for status reports: ok / missing / corrupt."""
    path = Path(path)
    if not path.exists():
        return "missing (created on first save)"
    try:
        json.loads(path.read_text())
        return "ok"
    except (OSError, ValueError):
        return "corrupt (will be rebuilt on next save)"
