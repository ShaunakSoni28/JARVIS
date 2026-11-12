"""Web adapter: runs the unchanged JARVIS orchestrator for one browser request.

Each visitor's memory, tasks and notes live in their own browser and are
sent with every request, so the server keeps nothing between requests and
visitors never see each other's data. Commands that would act on the
server itself (launching apps, reading its files, its camera and
microphone) are either disabled or handed back to the browser, which has
its own camera, microphone and voice.
"""

import base64
import binascii
import io
import re
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import persona  # noqa: E402
from core.memory import Memory  # noqa: E402
from core.orchestrator import Orchestrator  # noqa: E402
from modules.base import ModuleStatus  # noqa: E402
from modules.files import ALLOWED_EXTENSIONS, MAX_BYTES, FilesModule  # noqa: E402
from modules.nlp import ReflexBackend  # noqa: E402
from modules.notes import NotesModule  # noqa: E402
from modules.tasks import TasksModule  # noqa: E402

MAX_MESSAGE_CHARS = 500
MAX_ITEMS = 200          # facts, tasks and notes each
MAX_TEXT_CHARS = 500
MAX_TURNS = 20
MAX_IMAGE_BYTES = 5_000_000
MAX_IMAGE_PIXELS = 20_000_000
FAREWELLS = {"exit", "quit", "goodbye", "power down", "stop listening"}

# intent -> module that answered (drives the module lights in the UI)
MODULE_OF = {
    "time": "system", "vitals": "system", "open_app": "system",
    "weather": "knowledge", "lookup": "knowledge",
    "describe_image": "vision", "describe_deep": "vision",
    "analyze_image": "vision", "webcam": "vision",
    "read_file": "files", "summarize_file": "files",
    "explain_code": "files", "find_in_file": "files",
    "add_task": "tasks", "list_tasks": "tasks", "complete_task": "tasks",
    "delete_task": "tasks", "remind": "tasks", "reminders": "tasks", "today": "tasks",
    "take_note": "notes", "list_notes": "notes", "search_notes": "notes",
    "delete_note": "notes", "summarize_notes": "notes",
    "voice_on": "speech", "voice_off": "speech", "listen": "ears",
    "recall": "memory", "memory_search": "memory", "memory_forget": "memory",
    "memory_summary": "memory", "memory_topic": "memory", "remember": "memory",
    "calculate": "nlp", "chat": "nlp",
}

# desktop features the browser provides instead: intent -> (browser action, reply)
BROWSER_ACTIONS = {
    "webcam": ("camera", "Opening your camera, sir. Take the photo when ready."),
    "voice_on": ("voice_on", "Voice online. You should be hearing me now, sir."),
    "voice_off": ("voice_off", "Reverting to silent running, sir."),
    "analyze_image": ("upload", "Choose an image with the paperclip button and I shall have a look, sir."),
    "describe_image": ("upload", "Choose an image with the paperclip button and I shall have a look, sir."),
    "describe_deep": ("upload", "Choose an image with the paperclip button and I shall have a look, sir."),
}

DESKTOP_ONLY = {
    "open_app": ("Launching applications only works when I run on your own machine, sir. "
                 "This web version can't touch the computer it runs on."),
}

WEB_HELP = (
    "At your service, sir. By module:\n"
    "\n"
    "CONVERSATION   anything at all — routed to the best brain\n"
    "VOICE          microphone button to speak · voice on · voice off\n"
    "VISION         look at me (your camera) · paperclip button to analyze an image\n"
    "KNOWLEDGE      weather in Tokyo · who is Ada Lovelace · tell me about X\n"
    "SYSTEM         what time is it · system vitals (of my server)\n"
    "MEMORY         remember that X · what do you remember\n"
    "               search memory X · forget memory X · summarize my memories\n"
    "CALCULATOR     calculate (3^4 + 19) / 4 · what is 2+2\n"
    "TASKS          add task X · list tasks · complete task N · delete task N\n"
    "  & REMINDERS  remind me to X [at 5pm / on monday / tomorrow]\n"
    "               what are my reminders · what do I need to do today\n"
    "NOTES          take note X · list notes · search notes X · summarize notes\n"
    "FILES          read file README.md · explain code jarvis.py   (my own source only)\n"
    "STATUS         status report"
)

# the face detector is a shared global inside modules/vision.py
_VISION_LOCK = threading.Lock()


class RepoFiles(FilesModule):
    """Read-only access limited to JARVIS's own source files."""

    def _load(self, path: str):
        raw = Path(path)
        candidate = (raw if raw.is_absolute() else REPO_ROOT / raw).resolve()
        try:
            rel = candidate.relative_to(REPO_ROOT)
        except ValueError:
            rel = None
        if rel is None or not rel.parts or rel.parts[0] == "data" or \
                any(part.startswith(".") for part in rel.parts):
            return None, ("In this web version I can only read my own source files, sir — "
                          "try “explain code jarvis.py” or “read file README.md”."), candidate
        if not candidate.is_file():
            return None, f"There is no file called {rel} in my source, sir.", candidate
        if candidate.suffix.lower() not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            return None, f"I only read {allowed} files, sir.", candidate
        try:
            content = candidate.read_bytes()[:MAX_BYTES].decode("utf-8", errors="replace")
        except OSError:
            return None, f"{rel} resists reading, sir.", candidate
        return content, None, candidate

    def status(self) -> ModuleStatus:
        return ModuleStatus(self.name, True, "read-only, JARVIS's own source files")


class WebReflexBackend(ReflexBackend):
    """The offline reflexes, minus advice that only applies on the desktop."""

    def chat(self, prompt, history):
        reply = super().chat(prompt, history)
        if "install an Ollama model" in reply:
            return ("J.A.R.V.I.S. — Just A Rather Very Intelligent System, sir, here in web form. "
                    "My language core runs in the cloud when one is configured, and on reflexes otherwise.")
        if "My vision module" in reply:
            return ("My vision module handles that directly, sir — say “look at me” to use "
                    "your camera, or attach an image with the paperclip button.")
        if "my ears run fully offline" in reply:
            return "Press the microphone button and speak, sir."
        if "Ollama" in reply or "ollama" in reply:
            return ("That exceeds my offline reflexes, sir. I can still manage weather, "
                    "Wikipedia, arithmetic, tasks, notes, memory and images.")
        return reply


class WebOrchestrator(Orchestrator):
    """The desktop orchestrator, rewired for one sandboxed web request."""

    def __init__(self, data_dir: Path):
        super().__init__()
        self.memory = Memory(path=data_dir / "memory.json")
        self.tasks = TasksModule(path=data_dir / "tasks.json")
        self.notes = NotesModule(path=data_dir / "notes.json")
        self.files = RepoFiles()
        # no local model servers on a web host: cloud if a key is set, then reflexes
        self.nlp._backends = [b for b in self.nlp._backends if b.name == "cloud"] + [WebReflexBackend()]
        self.nlp.active = self.nlp._elect_backend()
        self.speech.status = lambda: ModuleStatus("speech", True, "your browser's voice (speaker button)")
        self.ears.status = lambda: ModuleStatus("ears", True, "your browser's speech recognition (mic button)")
        self.modules = [
            self.nlp, self.vision, self.speech, self.ears,
            self.system, self.knowledge, self.tasks, self.notes, self.files,
        ]
        self.routes = self._build_routes()
        for route in self.routes:
            if route.intent in DESKTOP_ONLY:
                route.handler = _constant(DESKTOP_ONLY[route.intent])
            elif route.intent in BROWSER_ACTIONS:
                route.handler = _constant(BROWSER_ACTIONS[route.intent][1])
            elif route.intent == "vitals":
                route.handler = lambda m, q: self.system.vitals_report().replace(
                    "House diagnostics, sir:", "Diagnostics for the server I'm running on, sir:")
            elif route.intent == "help":
                route.handler = _constant(WEB_HELP)

    def help_text(self) -> str:
        return WEB_HELP

    def analyze_upload(self, data_url: str, data_dir: Path, camera: bool) -> str:
        try:
            raw, ext = decode_image(data_url)
        except ValueError as exc:
            return f"I couldn't read that image, sir ({exc})."
        path = data_dir / (("camera" if camera else "upload") + ext)
        path.write_bytes(raw)
        with _VISION_LOCK:
            report = self.vision.analyze(str(path))
        if camera:
            report += "\n  • captured by your browser's camera"
        return report


def _constant(text):
    return lambda m, q: text


def decode_image(data_url: str) -> tuple[bytes, str]:
    """data:image/...;base64 URL -> (bytes, extension). Raises ValueError."""
    match = re.match(r"^data:image/(png|jpe?g|webp|gif|bmp);base64,([A-Za-z0-9+/=\s]+)$", data_url or "")
    if not match:
        raise ValueError("expected a PNG, JPEG, WebP, GIF or BMP image")
    try:
        raw = base64.b64decode(match.group(2), validate=False)
    except (binascii.Error, ValueError):
        raise ValueError("the image data is damaged") from None
    if not raw:
        raise ValueError("the image is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("the image is larger than 5 MB")
    ext = ".jpg" if match.group(1).startswith("jp") else "." + match.group(1)
    try:
        from PIL import Image
    except ImportError:
        return raw, ext
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            img.verify()
    except Exception:
        raise ValueError("that file isn't an image I can open") from None
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("the image has too many pixels")
    return raw, ext


# ---------------------------------------------------------------- browser state
def _text(value, limit=MAX_TEXT_CHARS) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value[:limit] if value else None


def _iso(value) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def _clean_task(item) -> dict | None:
    if not isinstance(item, dict) or not _text(item.get("text")):
        return None
    return {
        "text": _text(item["text"]),
        "status": "done" if item.get("status") == "done" else "open",
        "kind": "reminder" if item.get("kind") == "reminder" else "task",
        "created": _iso(item.get("created")) or datetime.now().isoformat(timespec="seconds"),
        "due": _iso(item.get("due")),
        "completed": _iso(item.get("completed")),
    }


def _clean_note(item) -> dict | None:
    if not isinstance(item, dict) or not _text(item.get("text")):
        return None
    return {
        "text": _text(item["text"]),
        "created": _iso(item.get("created")) or datetime.now().isoformat(timespec="seconds"),
    }


def _clean_list(value, cleaner) -> list:
    items = value if isinstance(value, list) else []
    cleaned = (cleaner(item) for item in items[:MAX_ITEMS])
    return [item for item in cleaned if item]


def _clean_turns(value) -> list[tuple[str, str]]:
    turns = []
    for item in (value if isinstance(value, list) else [])[-MAX_TURNS:]:
        if isinstance(item, (list, tuple)) and len(item) == 2 and item[0] in ("user", "assistant"):
            text = _text(item[1], 2000)
            if text:
                turns.append((item[0], text))
    return turns


def _write_state(data_dir: Path, state: dict) -> list[tuple[str, str]]:
    from core.store import save_json
    save_json(data_dir / "memory.json", {"facts": _clean_list(state.get("facts"), _text)})
    save_json(data_dir / "tasks.json", {"tasks": _clean_list(state.get("tasks"), _clean_task)})
    save_json(data_dir / "notes.json", {"notes": _clean_list(state.get("notes"), _clean_note)})
    return _clean_turns(state.get("turns"))


def _state_of(orch: WebOrchestrator) -> dict:
    return {
        "facts": orch.memory.facts[-MAX_ITEMS:],
        "tasks": orch.tasks.tasks[-MAX_ITEMS:],
        "notes": orch.notes.notes[-MAX_ITEMS:],
        "turns": [list(turn) for turn in orch.memory.recent_turns(MAX_TURNS)],
    }


# ---------------------------------------------------------------- entry points
def handle_request(payload: dict) -> dict:
    """One command (or one image) in, one reply plus the updated state out."""
    message = _text(payload.get("message"), MAX_MESSAGE_CHARS) or ""
    state = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    image = payload.get("image")
    camera = payload.get("kind") == "camera"
    action = None
    with tempfile.TemporaryDirectory(prefix="jarvis-") as tmp:
        data_dir = Path(tmp)
        turns = _write_state(data_dir, state)
        orch = WebOrchestrator(data_dir)
        for role, text in turns:
            orch.memory.add_turn(role, text)
        lowered = message.lower().strip(".!? ")
        if isinstance(image, str) and image:
            intent = "webcam" if camera else "analyze_image"
            reply = orch.analyze_upload(image, data_dir, camera)
            orch.memory.add_turn("user", message or ("look at me" if camera else "analyze image"))
            orch.memory.add_turn("assistant", reply)
        elif not message:
            intent, reply = "help", "Type a command, sir, or press the microphone and speak."
        elif lowered in {"listen", "voice input"}:
            intent, reply, action = "listen", "Listening, sir. Speak when ready.", "listen"
        elif lowered in FAREWELLS:
            intent, reply = "farewell", "Goodbye, sir. I shall be here when you need me."
        else:
            try:
                intent, reply = orch.dispatch(message)
            except Exception as exc:  # a module fault must not kill the session
                intent = "error"
                reply = (f"A transient fault in my circuits, sir ({type(exc).__name__}). "
                         "Carrying on.")
            action = BROWSER_ACTIONS.get(intent, (None, None))[0]
        result = {
            "reply": reply,
            "intent": intent,
            "module": MODULE_OF.get(intent, "core"),
            "action": action,
            "brain": orch.nlp.active.name,
            "state": _state_of(orch),
        }
    return result


def hello() -> dict:
    """Boot report for the UI: greeting, module lights and the active brain."""
    with tempfile.TemporaryDirectory(prefix="jarvis-") as tmp:
        orch = WebOrchestrator(Path(tmp))
        modules = [module.status() for module in orch.modules]
        return {
            "greeting": persona.greeting(),
            "modules": [{"name": s.name, "online": s.online, "detail": s.detail} for s in modules],
            "brain": orch.nlp.active.name,
        }
