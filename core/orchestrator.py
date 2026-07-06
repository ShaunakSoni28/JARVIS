"""Orchestrator — JARVIS's prefrontal cortex.

Classifies each utterance into an intent and dispatches it to the
owning module. Anything unclassified flows to the NLP brain.
"""

import re
from dataclasses import dataclass
from typing import Callable

from core.memory import Memory
from modules.ears import EarsModule
from modules.knowledge import KnowledgeModule
from modules.nlp import NLPModule
from modules.speech import SpeechModule
from modules.system import SystemModule
from modules.vision import VisionModule


@dataclass
class Route:
    intent: str
    pattern: re.Pattern
    handler: Callable[[re.Match, str], str]


def _camera_index(query: str) -> int | None:
    """'look at me with camera 1' → 1; no explicit camera → None."""
    match = re.search(r"\bcamera\s+(\d)\b", query, re.I)
    return int(match.group(1)) if match else None


def clean_place(raw: str | None) -> str | None:
    """Trim politeness and punctuation from a captured city name."""
    if not raw:
        return None
    place = raw.strip(" ?.!,")
    for suffix in ("please", "right now", "today", "now"):
        if place.lower().endswith(" " + suffix):
            place = place[: -len(suffix) - 1].rstrip(" ?.!,")
    return place or None


class Orchestrator:
    def __init__(self):
        self.nlp = NLPModule()
        self.vision = VisionModule()
        self.speech = SpeechModule()
        self.ears = EarsModule()
        self.system = SystemModule()
        self.knowledge = KnowledgeModule()
        self.memory = Memory()
        self.modules = [
            self.nlp, self.vision, self.speech, self.ears,
            self.system, self.knowledge,
        ]
        self.routes = self._build_routes()

    def _build_routes(self) -> list[Route]:
        r = re.compile
        return [
            Route("time", r(r"\b(?:what(?:'s| is) the (?:time|date)|what time|(?:time|date|day) (?:is it|today)|current time)\b", re.I),
                  lambda m, q: self.system.time_report()),
            # keywords stay specific ("battery level", not "battery") so
            # lookups like "best battery for a drone" aren't hijacked
            Route("vitals", r(r"\b(?:vitals|diagnostics|system (?:status|stats)|cpu (?:load|usage)|memory usage|battery (?:level|status|percentage)|disk space)\b", re.I),
                  lambda m, q: self.system.vitals_report()),
            Route("open_app", r(r"^open(?:\s+up)?\s+(?!the\b)([\w .-]+?)(?:\s+for me)?(?:\s+and\b.*)?\s*[?.!]*$", re.I),
                  lambda m, q: self.system.open_app(m.group(1))),
            # greedy .* latches the LAST in/for/at: "weather for tomorrow in Paris" → Paris
            Route("weather", r(r"\bweather\b(?:.*\b(?:in|for|at)\s+([\w .'-]+?))?\s*[?.!]*$", re.I),
                  lambda m, q: self.knowledge.weather(clean_place(m.group(1)) or "Boston")),
            Route("analyze_image", r(r"\b(?:analy[sz]e|look at|describe)\s+(?:image|photo|picture)?\s*([\S]+\.(?:png|jpe?g|gif|bmp|webp))", re.I),
                  lambda m, q: self.vision.analyze(m.group(1))),
            Route("webcam", r(r"\b(?:look at me|what do you see|take a (?:picture|photo|snapshot)|use the camera|through the camera|can you see me)\b", re.I),
                  lambda m, q: self.vision.see(camera=_camera_index(q))),
            # toggles must be the whole utterance: "what is silent hill" is a lookup
            Route("voice_on", r(r"^\s*(?:voice on|unmute|speak up)\s*[?.!]*$", re.I),
                  lambda m, q: self.speech.set_enabled(True)),
            Route("voice_off", r(r"^\s*(?:voice off|mute|silence|silent running)\s*[?.!]*$", re.I),
                  lambda m, q: self.speech.set_enabled(False)),
            # recall must outrank remember: "what do you remember" contains both
            Route("recall", r(r"\bwhat do you (remember|know about me)\b|\byour memor(y|ies)\b", re.I),
                  lambda m, q: self._recall()),
            # imperative only: "do you remember X" / "I can't remember X" are not storage requests
            Route("remember", r(r"^(?:please\s+)?remember\b", re.I),
                  lambda m, q: self._remember(q)),
            Route("calculate", r(r"\b(?:calculate|compute|what is|what's)\s+([-\d(][\d()., */+^ -]*?)(?:\s*please)?\s*[?.!]*$", re.I),
                  lambda m, q: self.nlp.calculate(m.group(1).replace("^", "**"))),
            Route("lookup", r(r"\b(?:who is|who was|what is|what's|look up|search(?: for)?|tell me about)\s+(.+)", re.I),
                  lambda m, q: self.knowledge.lookup(m.group(1).rstrip("?"))),
            Route("status", r(r"\b(status report|self.?diagnos|are you (online|there|ok))\b", re.I),
                  lambda m, q: self.status_report()),
            Route("help", r(r"^help$|\bwhat can you do\b", re.I),
                  lambda m, q: self.help_text()),
        ]

    def classify(self, query: str) -> str:
        for route in self.routes:
            if route.pattern.search(query):
                return route.intent
        return "chat"

    def dispatch(self, query: str) -> tuple[str, str]:
        """Returns (intent, response)."""
        query = query.strip()
        self.memory.add_turn("user", query)
        response = None
        intent = "chat"
        for route in self.routes:
            match = route.pattern.search(query)
            if match:
                intent = route.intent
                response = route.handler(match, query)
                break
        if response is None:
            response = self.nlp.chat(query, self.memory.recent_turns())
        self.memory.add_turn("assistant", response)
        return intent, response

    def _remember(self, query: str) -> str:
        fact = self.memory.remember(query)
        if fact is None:
            return "Remember what precisely, sir?"
        return f"Committed to memory, sir: “{fact}”."

    def _recall(self) -> str:
        facts = self.memory.recall()
        if not facts:
            return "My long-term memory is empty, sir. A blank slate."
        lines = ["From my records, sir:"]
        lines += [f"  • {fact}" for fact in facts]
        return "\n".join(lines)

    def status_report(self) -> str:
        lines = ["Module status, sir:"]
        for module in self.modules:
            s = module.status()
            light = "●" if s.online else "○"
            lines.append(f"  {light} {s.name:<10} {s.detail}")
        return "\n".join(lines)

    def help_text(self) -> str:
        return (
            "At your service, sir. I currently answer to:\n"
            "  • conversation        — anything at all (NLP brain)\n"
            "  • \"weather in Tokyo\"  — live forecasts (Open-Meteo)\n"
            "  • \"who is Ada Lovelace\" — knowledge lookups (Wikipedia/DDG)\n"
            "  • \"analyze image x.png\" — computer vision report\n"
            "  • \"look at me\" / \"take a picture\" — webcam snapshot + analysis\n"
            "  • \"system vitals\"     — CPU, memory, disk, battery\n"
            "  • \"what time is it\"   — the clock\n"
            "  • \"open Safari\"       — application launcher\n"
            "  • \"calculate 3^4/9\"   — safe arithmetic\n"
            "  • \"remember that ...\" / \"what do you remember\"\n"
            "  • \"voice on\" / \"voice off\" — text-to-speech\n"
            "  • \"listen\"            — speak one command instead of typing\n"
            "  • \"status report\"     — module health\n"
            "  (launch with --listen for hands-free conversation mode)"
        )
