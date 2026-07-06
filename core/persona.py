"""J.A.R.V.I.S. persona — the butler's voice.

Every module produces raw facts; this layer dresses them in the
measured, faintly amused tone of a British AI butler.
"""

import random
from datetime import datetime

ADDRESSEE = "sir"

_STARTUP_LINES = [
    "All systems nominal. How may I be of service?",
    "Diagnostics complete. I am, as ever, at your disposal.",
    "Good {daypart}, {addressee}. JARVIS online.",
]


def daypart(now: datetime | None = None) -> str:
    hour = (now or datetime.now()).hour
    if hour < 5:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"


def greeting() -> str:
    line = random.choice(_STARTUP_LINES)
    return line.format(daypart=daypart(), addressee=ADDRESSEE)


def dress(text: str, source: str = "") -> str:
    """Attach the module attribution tag used by the console UI."""
    tag = f"[{source}] " if source else ""
    return f"{tag}{text}"
