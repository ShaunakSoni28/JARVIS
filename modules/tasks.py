"""Tasks & reminders module — a local to-do list with due dates.

Storage: data/tasks.json. Date/time phrases are parsed by parse_when;
when a phrase can't be understood the module asks for clarification
instead of guessing.
"""

import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

from core.store import load_json, save_json
from .base import Module, ModuleStatus

TASKS_FILE = Path(__file__).resolve().parent.parent / "data" / "tasks.json"

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_DAYPARTS = {
    "tonight": (20, 0),
    "this morning": (9, 0),
    "this afternoon": (15, 0),
    "this evening": (19, 0),
}
_AMPM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
_HHMM_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_DUE_MARKER_RE = re.compile(r"\s+\b(?:at|on)\b\s+", re.I)


def parse_when(phrase: str, now: datetime | None = None) -> datetime | None:
    """Parse 'tomorrow', 'monday at 3pm', '14:00', 'tonight'… or None.

    A bare weekday means the NEXT occurrence (a week out if said on that
    same weekday). A bare time already past today rolls to tomorrow.
    A day without a time defaults to 9:00.
    """
    now = now or datetime.now()
    text = phrase.strip().lower()
    day: date | None = None
    clock: tuple[int, int] | None = None
    matched = False

    for key, hm in _DAYPARTS.items():
        if key in text:
            day, clock, matched = now.date(), hm, True
            text = text.replace(key, " ")
            break

    if "tomorrow" in text:
        day, matched = now.date() + timedelta(days=1), True
    elif "today" in text:
        day, matched = now.date(), True
    else:
        for name, weekday in _WEEKDAYS.items():
            if re.search(rf"\b{name}\b", text):
                delta = (weekday - now.weekday()) % 7 or 7
                day, matched = now.date() + timedelta(days=delta), True
                break

    m = _AMPM_RE.search(text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        if not (1 <= hour <= 12 and minute < 60):
            return None
        if m.group(3).lower() == "pm" and hour != 12:
            hour += 12
        elif m.group(3).lower() == "am" and hour == 12:
            hour = 0
        clock, matched = (hour, minute), True
    elif clock is None:
        m = _HHMM_RE.search(text)
        if m:
            hour, minute = int(m.group(1)), int(m.group(2))
            if hour > 23 or minute > 59:
                return None
            clock, matched = (hour, minute), True

    if not matched:
        return None
    if day is None:
        day = now.date()
        candidate = datetime.combine(day, time(*clock))
        if candidate <= now:  # bare time already past → tomorrow
            day += timedelta(days=1)
    if clock is None:
        clock = (9, 0)
    return datetime.combine(day, time(*clock))


_WEEKDAY_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")


def _is_when_phrase(text: str) -> bool:
    """True if the text is ONLY time words — so 'the tower' isn't a
    deadline but 'on monday at 3pm' is."""
    t = " " + text.strip().lower() + " "
    for key in _DAYPARTS:
        t = t.replace(key, " ")
    t = re.sub(r"\b(?:today|tomorrow|tonight)\b", " ", t)
    t = _WEEKDAY_RE.sub(" ", t)
    t = _AMPM_RE.sub(" ", t)
    t = _HHMM_RE.sub(" ", t)
    t = re.sub(r"\b(?:at|on|next|this)\b", " ", t)
    return not re.search(r"\w", t)


def _split_due(text: str) -> tuple[str, datetime | None, bool]:
    """'call mom at 5pm' → ('call mom', dt, True).

    Only a trailing suffix made purely of time words becomes the due
    date, so 'work on the project tomorrow' keeps its full text and
    'pick up the suit at the tower' isn't guessed at. Third element:
    whether an at/on marker was present (drives the clarification ask).
    """
    words = text.split()
    for n in range(min(5, len(words) - 1), 0, -1):
        tail = " ".join(words[-n:])
        if _is_when_phrase(tail):
            when = parse_when(tail)
            head = " ".join(words[:-n]).strip().rstrip(",")
            if when and head:
                return head, when, True
    return text.strip(), None, bool(_DUE_MARKER_RE.search(text))


class TasksModule(Module):
    name = "tasks"
    description = "local to-do list and reminders (data/tasks.json)"

    def __init__(self, path: Path = TASKS_FILE):
        self.path = path
        payload = load_json(path, {})
        items = payload.get("tasks")
        self.tasks: list[dict] = items if isinstance(items, list) else []

    def _save(self) -> None:
        save_json(self.path, {"tasks": self.tasks})

    def _stamp(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def add(self, text: str, due: datetime | None = None,
            kind: str = "task") -> str:
        text = text.strip().rstrip(".!?")
        if not text:
            return "Add what precisely, sir?"
        self.tasks.append({
            "text": text,
            "status": "open",
            "kind": kind,
            "created": self._stamp(),
            "due": due.isoformat(timespec="minutes") if due else None,
            "completed": None,
        })
        self._save()
        noun = "reminder" if kind == "reminder" else "task"
        suffix = f" for {due.strftime('%A %-I:%M %p')}" if due else ""
        return f"Noted, sir — {noun} #{len(self.tasks)}{suffix}: “{text}”."

    def remind(self, text: str) -> str:
        head, due, had_marker = _split_due(text)
        if had_marker and due is None:
            return (
                "I couldn't quite read the time in that, sir. Try "
                "“remind me to <task> at 5pm”, “… tomorrow”, or "
                "“… on monday at 3pm” — or say “add task <task>” "
                "for no deadline."
            )
        return self.add(head, due, kind="reminder")

    def _fmt(self, index: int, task: dict) -> str:
        mark = "✓" if task["status"] == "done" else "•"
        line = f"  {mark} {index}. {task['text']}"
        if task.get("due"):
            due = datetime.fromisoformat(task["due"])
            overdue = task["status"] == "open" and due < datetime.now()
            line += f"  (due {due.strftime('%a %b %-d, %-I:%M %p')}"
            line += " — OVERDUE)" if overdue else ")"
        return line

    def list_tasks(self) -> str:
        if not self.tasks:
            return "The task list is empty, sir. Enviably so."
        lines = ["Your tasks, sir:"]
        lines += [self._fmt(i, t) for i, t in enumerate(self.tasks, 1)]
        return "\n".join(lines)

    def reminders(self) -> str:
        due_items = [
            (i, t) for i, t in enumerate(self.tasks, 1)
            if t["status"] == "open" and (t["kind"] == "reminder" or t.get("due"))
        ]
        if not due_items:
            return "No reminders pending, sir."
        lines = ["Your reminders, sir:"]
        lines += [self._fmt(i, t) for i, t in due_items]
        return "\n".join(lines)

    def today(self) -> str:
        now = datetime.now()
        end_of_day = datetime.combine(now.date(), time(23, 59))
        timed, undated = [], []
        for i, t in enumerate(self.tasks, 1):
            if t["status"] != "open":
                continue
            if t.get("due"):
                if datetime.fromisoformat(t["due"]) <= end_of_day:
                    timed.append((i, t))
            else:
                undated.append((i, t))
        if not timed and not undated:
            return "Nothing on the docket today, sir."
        lines = ["Today's agenda, sir:"]
        lines += [self._fmt(i, t) for i, t in timed]
        if undated:
            lines.append("  (no deadline:)")
            lines += [self._fmt(i, t) for i, t in undated]
        return "\n".join(lines)

    def _valid_index(self, number: int) -> bool:
        return 1 <= number <= len(self.tasks)

    def complete(self, number: int) -> str:
        if not self._valid_index(number):
            return (f"There is no task #{number}, sir — say “list tasks” "
                    "to see the numbering.")
        task = self.tasks[number - 1]
        if task["status"] == "done":
            return f"Task #{number} was already done, sir."
        task["status"] = "done"
        task["completed"] = self._stamp()
        self._save()
        return f"Task #{number} marked complete, sir: “{task['text']}”."

    def delete(self, number: int) -> str:
        if not self._valid_index(number):
            return (f"There is no task #{number}, sir — say “list tasks” "
                    "to see the numbering.")
        task = self.tasks.pop(number - 1)
        self._save()
        return f"Task removed, sir: “{task['text']}”."

    def counts(self) -> tuple[int, int, int]:
        """(open, done, reminders-with-due) for the status report."""
        open_n = sum(1 for t in self.tasks if t["status"] == "open")
        done_n = len(self.tasks) - open_n
        reminders = sum(
            1 for t in self.tasks
            if t["status"] == "open" and (t["kind"] == "reminder" or t.get("due"))
        )
        return open_n, done_n, reminders

    def status(self) -> ModuleStatus:
        open_n, done_n, _ = self.counts()
        return ModuleStatus(self.name, True, f"{open_n} open, {done_n} done")
