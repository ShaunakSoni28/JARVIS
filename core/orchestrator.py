"""Orchestrator — JARVIS's prefrontal cortex.

Classifies each utterance into an intent and dispatches it to the
owning module. Anything unclassified flows to the NLP brain.
"""

import re
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.memory import MEMORY_FILE, Memory
from core.store import file_health, load_json
from modules.ears import EarsModule
from modules.files import FilesModule
from modules.knowledge import KnowledgeModule
from modules.nlp import NLPModule
from modules.notes import NotesModule
from modules.speech import SpeechModule
from modules.system import SystemModule
from modules.tasks import TasksModule
from modules.vision import VisionModule

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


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
        self.tasks = TasksModule()
        self.notes = NotesModule()
        self.files = FilesModule()
        self.memory = Memory()
        self.modules = [
            self.nlp, self.vision, self.speech, self.ears,
            self.system, self.knowledge, self.tasks, self.notes, self.files,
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
            # LLM vision outranks statistical analysis for these phrasings
            Route("describe_image", r(r"\b(?:describe image|what(?:'s| is) in (?:this|the) image)\s+([\S]+\.(?:png|jpe?g|gif|bmp|webp))", re.I),
                  lambda m, q: self.vision.describe(m.group(1))),
            Route("describe_deep", r(r"\banaly[sz]e image deeply\s+([\S]+\.(?:png|jpe?g|gif|bmp|webp))", re.I),
                  lambda m, q: self.vision.describe(m.group(1), deep=True)),
            Route("analyze_image", r(r"\b(?:analy[sz]e|look at|describe)\s+(?:image|photo|picture)?\s*([\S]+\.(?:png|jpe?g|gif|bmp|webp))", re.I),
                  lambda m, q: self.vision.analyze(m.group(1))),
            Route("webcam", r(r"\b(?:look at me|what do you see|take a (?:picture|photo|snapshot)|use the camera|through the camera|can you see me)\b", re.I),
                  lambda m, q: self.vision.see(camera=_camera_index(q))),
            # file reader (read-only; extension allowlist inside the module)
            Route("read_file", r(r"^read file\s+(\S+)\s*$", re.I),
                  lambda m, q: self.files.read_file(m.group(1))),
            Route("summarize_file", r(r"^summari[sz]e file\s+(\S+)\s*$", re.I),
                  lambda m, q: self.files.summarize(m.group(1), self.nlp)),
            Route("explain_code", r(r"^explain code\s+(\S+)\s*$", re.I),
                  lambda m, q: self.files.explain_code(m.group(1), self.nlp)),
            Route("find_in_file", r(r"^find in file\s+(\S+)\s+(.+)$", re.I),
                  lambda m, q: self.files.find(m.group(1), m.group(2))),
            # tasks & reminders
            Route("add_task", r(r"^(?:add|new) task[:,]?\s+(.+)$", re.I),
                  lambda m, q: self.tasks.add(m.group(1))),
            Route("list_tasks", r(r"^(?:list|show)(?: my)? tasks?\s*[?.!]*$", re.I),
                  lambda m, q: self.tasks.list_tasks()),
            Route("complete_task", r(r"^(?:complete|finish|done) task\s+#?(\d+)\s*$", re.I),
                  lambda m, q: self.tasks.complete(int(m.group(1)))),
            Route("delete_task", r(r"^(?:delete|remove) task\s+#?(\d+)\s*$", re.I),
                  lambda m, q: self.tasks.delete(int(m.group(1)))),
            Route("remind", r(r"^remind me to\s+(.+)$", re.I),
                  lambda m, q: self.tasks.remind(m.group(1))),
            Route("reminders", r(r"\bwhat are my reminders\b|^(?:list|show) reminders\s*[?.!]*$", re.I),
                  lambda m, q: self.tasks.reminders()),
            Route("today", r(r"\bwhat do i (?:need|have) to do today\b|^today'?s agenda\s*[?.!]*$", re.I),
                  lambda m, q: self.tasks.today()),
            # notes
            Route("take_note", r(r"^take (?:a )?note[:,]?\s+(.+)$", re.I),
                  lambda m, q: self.notes.take(m.group(1))),
            Route("list_notes", r(r"^(?:list|show)(?: my)? notes\s*[?.!]*$", re.I),
                  lambda m, q: self.notes.list_notes()),
            Route("search_notes", r(r"^search notes?(?: for)?\s+(.+)$", re.I),
                  lambda m, q: self.notes.search(m.group(1))),
            Route("delete_note", r(r"^(?:delete|remove) note\s+#?(\d+)\s*$", re.I),
                  lambda m, q: self.notes.delete(int(m.group(1)))),
            Route("summarize_notes", r(r"^summari[sz]e(?: my)? notes\s*[?.!]*$", re.I),
                  lambda m, q: self.notes.summarize(self.nlp)),
            # toggles must be the whole utterance: "what is silent hill" is a lookup
            Route("voice_on", r(r"^\s*(?:voice on|unmute|speak up)\s*[?.!]*$", re.I),
                  lambda m, q: self.speech.set_enabled(True)),
            Route("voice_off", r(r"^\s*(?:voice off|mute|silence|silent running)\s*[?.!]*$", re.I),
                  lambda m, q: self.speech.set_enabled(False)),
            # memory: recall outranks remember ("what do you remember"
            # contains both); "know about me" stays recall, other topics
            # search the fact store
            Route("recall", r(r"\bwhat do you (remember|know about me)\b", re.I),
                  lambda m, q: self._recall()),
            Route("memory_search", r(r"^search memor(?:y|ies)(?: for)?\s+(.+)$", re.I),
                  lambda m, q: self._memory_search(m.group(1))),
            # deletion ONLY on an explicit forget command, never implied
            Route("memory_forget", r(r"^forget (?:memory|memories|about)\s+(.+)$", re.I),
                  lambda m, q: self._memory_forget(m.group(1))),
            Route("memory_summary", r(r"^summari[sz]e (?:my )?memor(?:y|ies)\s*[?.!]*$|\byour memor(?:y|ies)\b", re.I),
                  lambda m, q: self._memory_summary()),
            Route("memory_topic", r(r"^what do you know about\s+(.+)$", re.I),
                  lambda m, q: self._memory_topic(m.group(1).rstrip("?"))),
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

    def _memory_search(self, keyword: str) -> str:
        hits = self.memory.search(keyword)
        if not hits:
            return f"Nothing in my memory mentions {keyword.strip()!r}, sir."
        lines = [f"Memories mentioning {keyword.strip()!r}, sir:"]
        lines += [f"  • {fact}" for fact in hits]
        return "\n".join(lines)

    def _memory_forget(self, keyword: str) -> str:
        removed = self.memory.forget_matching(keyword)
        if not removed:
            return (f"Nothing in my memory matches {keyword.strip()!r}, "
                    "sir — nothing forgotten.")
        lines = [f"Forgotten as requested, sir ({len(removed)} item(s)):"]
        lines += [f"  • {fact}" for fact in removed]
        return "\n".join(lines)

    def _memory_summary(self) -> str:
        facts = self.memory.recall()
        if not facts:
            return "My long-term memory is empty, sir — nothing to summarize."
        if self.nlp.llm_online():
            try:
                return self.nlp.chat(
                    "Summarize what you know from these stored facts in at "
                    "most three sentences:\n" +
                    "\n".join(f"- {f}" for f in facts[:50])
                )
            except Exception:
                pass  # offline digest below
        lines = [f"I hold {len(facts)} memories, sir. Among them:"]
        lines += [f"  • {fact}" for fact in facts[:8]]
        return "\n".join(lines)

    def _memory_topic(self, topic: str) -> str:
        hits = self.memory.search(topic)
        if hits:
            lines = [f"On the subject of {topic.strip()!r}, sir:"]
            lines += [f"  • {fact}" for fact in hits]
            return "\n".join(lines)
        return (f"I have no stored memories about {topic.strip()!r}, sir — "
                f"say “who is {topic.strip()}” for a knowledge lookup, or "
                "“remember that …” to teach me.")

    @staticmethod
    def _internet_reachable(timeout: float = 1.0) -> bool:
        try:
            socket.create_connection(("en.wikipedia.org", 443), timeout).close()
            return True
        except OSError:
            return False

    def status_report(self) -> str:
        lines = ["Status report, sir.", "", "MODULES"]
        for module in self.modules:
            s = module.status()
            light = "●" if s.online else "○"
            lines.append(f"  {light} {s.name:<10} {s.detail}")

        lines += ["", "BRAIN BACKENDS"]
        lines += self.nlp.backend_report()

        open_n, done_n, reminders_n = self.tasks.counts()
        lines += [
            "", "DATA",
            f"  memory   {len(self.memory.recall())} facts "
            f"({file_health(self.memory.path)})",
            f"  tasks    {open_n} open, {done_n} done, "
            f"{reminders_n} reminders ({file_health(self.tasks.path)})",
            f"  notes    {len(self.notes.notes)} notes "
            f"({file_health(self.notes.path)})",
        ]

        online = self._internet_reachable()
        lines += [
            "", "ENVIRONMENT",
            f"  {'●' if online else '○'} internet   "
            + ("reachable — knowledge lookups live"
               if online else "unreachable — weather/wikipedia offline"),
            "  ● camera    probed on demand (say 'look at me')",
        ]

        selftest = load_json(DATA_DIR / "last_selftest.json", {})
        bench = load_json(DATA_DIR / "last_benchmark.json", {})
        lines += ["", "LAST RUNS"]
        if selftest:
            verdict = "all green" if selftest.get("passed") else \
                f"{selftest.get('failures', '?')} failing"
            lines.append(f"  self-test  {selftest.get('tests', '?')} tests, "
                         f"{verdict}  ({selftest.get('when', '')[:16]})")
        else:
            lines.append("  self-test  not yet recorded (run loops/self_test.py)")
        if bench:
            verdict = "all targets met" if bench.get("all_met") else "targets missed"
            lines.append(f"  benchmark  boot {bench.get('cold_boot_s', '?')}s — "
                         f"{verdict}  ({bench.get('when', '')[:16]})")
        else:
            lines.append("  benchmark  not yet recorded (run loops/benchmark.py)")
        return "\n".join(lines)

    def help_text(self) -> str:
        return (
            "At your service, sir. By module:\n"
            "\n"
            "CONVERSATION   anything at all — routed to the best brain\n"
            "VOICE          listen · voice on · voice off   (--listen = hands-free)\n"
            "VISION         look at me · take a picture · analyze image x.png\n"
            "               describe image x.png · what is in this image x.png\n"
            "               analyze image deeply x.png   (needs `ollama pull llava`)\n"
            "KNOWLEDGE      weather in Tokyo · who is Ada Lovelace · tell me about X\n"
            "SYSTEM         system vitals · what time is it · open Safari\n"
            "MEMORY         remember that X · what do you remember\n"
            "               search memory X · forget memory X · summarize my memories\n"
            "               what do you know about X\n"
            "CALCULATOR     calculate (3^4 + 19) / 4 · what is 2+2\n"
            "TASKS          add task X · list tasks · complete task N · delete task N\n"
            "  & REMINDERS  remind me to X [at 5pm / on monday / tomorrow]\n"
            "               what are my reminders · what do I need to do today\n"
            "NOTES          take note X · list notes · search notes X\n"
            "               delete note N · summarize notes\n"
            "FILES          read file P · summarize file P · explain code P\n"
            "               find in file P keyword     (txt md py json csv only)\n"
            "STATUS & TEST  status report · loops/self_test.py · loops/benchmark.py"
        )
