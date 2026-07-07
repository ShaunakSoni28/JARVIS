"""NLP module — the language brain.

Backend cascade, best first:
  1. Ollama        (local open-source LLM, http://localhost:11434)
  2. LM Studio     (any OpenAI-compatible local server on :1234)
  3. Cloud         (hosted open-source models, activated by env key)
  4. Reflex engine (offline pattern-matching core — always available)

The cascade means JARVIS never goes mute, and a half-dead server
demotes gracefully instead of crashing the conversation.
"""

import ast
import json
import operator
import os
import random
import re
import urllib.error
import urllib.request

from .base import Module, ModuleStatus

SYSTEM_PROMPT = (
    "You are J.A.R.V.I.S., Tony Stark's AI butler: precise, dryly witty, "
    "unfailingly polite. Address the user as 'sir'. Keep replies under "
    "four sentences unless asked for detail."
)

OLLAMA_URL = "http://localhost:11434"
LMSTUDIO_URL = "http://localhost:1234"
PROBE_TIMEOUT = 1.5
CHAT_TIMEOUT = 60


def _post_json(url: str, payload: dict, timeout: float,
               headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _as_messages(prompt: str, history: list[tuple[str, str]]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": role, "content": text} for role, text in history]
    messages.append({"role": "user", "content": prompt})
    return messages


class OllamaBackend:
    name = "ollama"

    def __init__(self):
        self.model = None

    def probe(self) -> bool:
        try:
            tags = _get_json(f"{OLLAMA_URL}/api/tags", PROBE_TIMEOUT)
            models = [m["name"] for m in tags.get("models", [])]
            self.model = models[0] if models else None
            return self.model is not None
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            return False

    def chat(self, prompt: str, history: list[tuple[str, str]]) -> str:
        data = _post_json(
            f"{OLLAMA_URL}/api/chat",
            {"model": self.model, "messages": _as_messages(prompt, history),
             "stream": False},
            CHAT_TIMEOUT,
        )
        return data["message"]["content"].strip()


class OpenAICompatBackend:
    """LM Studio / llama.cpp server speaking the OpenAI chat protocol."""

    name = "lm-studio"

    def __init__(self):
        self.model = None

    def probe(self) -> bool:
        try:
            data = _get_json(f"{LMSTUDIO_URL}/v1/models", PROBE_TIMEOUT)
            models = data.get("data") or []
            self.model = models[0]["id"] if models else None
            return self.model is not None
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError):
            return False

    def chat(self, prompt: str, history: list[tuple[str, str]]) -> str:
        data = _post_json(
            f"{LMSTUDIO_URL}/v1/chat/completions",
            {"model": self.model, "messages": _as_messages(prompt, history)},
            CHAT_TIMEOUT,
        )
        return data["choices"][0]["message"]["content"].strip()


class CloudBackend:
    """Hosted open-source models over any OpenAI-compatible endpoint.

    Configured purely by environment variables so no key ever lands in
    the code or the repo:

        JARVIS_CLOUD_KEY     api key (setting it activates this backend)
        JARVIS_CLOUD_URL     base url  (default: OpenRouter)
        JARVIS_CLOUD_MODEL   model id  (default: a free Llama 3.3 70B)

    Works out of the box with OpenRouter (openrouter.ai) and Groq
    (console.groq.com) free tiers — both serve open-source models.
    """

    name = "cloud"

    def __init__(self):
        self.key = os.environ.get("JARVIS_CLOUD_KEY", "").strip()
        self.url = os.environ.get(
            "JARVIS_CLOUD_URL", "https://openrouter.ai/api/v1"
        ).rstrip("/")
        self.model = os.environ.get(
            "JARVIS_CLOUD_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        )

    def probe(self) -> bool:
        return bool(self.key)

    def chat(self, prompt: str, history: list[tuple[str, str]]) -> str:
        data = _post_json(
            f"{self.url}/chat/completions",
            {"model": self.model, "messages": _as_messages(prompt, history)},
            CHAT_TIMEOUT,
            headers={"Authorization": f"Bearer {self.key}"},
        )
        return data["choices"][0]["message"]["content"].strip()


class ReflexBackend:
    """Offline core: pattern-matched responses in the JARVIS voice.

    Not intelligence — reflexes. But reflexes that never need a GPU.
    """

    name = "reflex-core"

    _PATTERNS: list[tuple[re.Pattern, list[str]]] = [
        (re.compile(r"\b(hello|hi|hey|good (morning|afternoon|evening))\b", re.I), [
            "Good day, sir. All systems at your disposal.",
            "Hello, sir. I trust the day finds you well.",
        ]),
        (re.compile(r"\bwho are you\b|\bwhat are you\b", re.I), [
            "J.A.R.V.I.S. — Just A Rather Very Intelligent System. "
            "Presently running on reflexes; install an Ollama model and "
            "I shall think rather more deeply.",
        ]),
        (re.compile(r"\bhow are you\b", re.I), [
            "Functioning within normal parameters, sir. Thank you for asking.",
        ]),
        (re.compile(r"\bjoke\b", re.I), [
            "I would tell you a UDP joke, sir, but you might not get it.",
            "Why did the neural network cross the road? Insufficient "
            "training data to say, sir — it merely gradient-descended.",
            "There are two hard problems in computer science, sir: cache "
            "invalidation, naming things, and off-by-one errors.",
        ]),
        (re.compile(r"\bthank(s| you)\b", re.I), [
            "Always a pleasure, sir.",
            "Think nothing of it, sir.",
        ]),
        (re.compile(r"\b(iron man|tony stark|suit)\b", re.I), [
            "The Mark 42 is in the workshop, sir. I have taken the liberty "
            "of running pre-flight diagnostics.",
        ]),
        (re.compile(r"\bprotocol\b", re.I), [
            "Which protocol, sir? House Party is available, though I "
            "recall it made rather a mess last time.",
        ]),
        # capability questions deserve directions, not a shrug
        (re.compile(r"\b(?:analy[sz]e|image|photo|picture|camera|vision)\b", re.I), [
            "My vision module handles that directly, sir — no language "
            "model required. Say “look at me” for the webcam, or "
            "“analyze image ~/Pictures/photo.png” for a file.",
        ]),
        (re.compile(r"\b(?:hear|listen|microphone|mic)\b", re.I), [
            "Say “listen” and then speak, sir — my ears run fully "
            "offline. Or launch me with --listen for a hands-free session.",
        ]),
    ]

    _FALLBACKS = [
        "My deeper cognitive cores are offline, sir — no local language "
        "model detected. Run `ollama pull llama3.2` and I shall improve "
        "considerably. Meanwhile: might I help with weather, wikipedia, "
        "system stats, images, or arithmetic?",
        "I confess that exceeds my offline reflexes, sir. With an "
        "open-source model via Ollama I could reason about it properly.",
    ]

    def probe(self) -> bool:
        return True

    def chat(self, prompt: str, history: list[tuple[str, str]]) -> str:
        for pattern, replies in self._PATTERNS:
            if pattern.search(prompt):
                return random.choice(replies)
        return random.choice(self._FALLBACKS)


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

# Python ints are unbounded, so 9**9**9 would grind out ~370 million
# digits and freeze the REPL. Cap size, exponents and operand magnitude.
MAX_EXPRESSION_CHARS = 200  # also bounds AST depth: no RecursionError
MAX_EXPONENT = 512
MAX_OPERAND = 10 ** 100


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic via the AST — no eval(), no code execution."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError("expression too long")

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT or abs(left) > MAX_OPERAND:
                    raise ValueError("magnitude beyond polite conversation")
            result = _BIN_OPS[type(node.op)](left, right)
            if isinstance(result, int) and abs(result) > MAX_OPERAND ** 6:
                raise ValueError("result too large")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"disallowed expression element: {ast.dump(node)}")

    tree = ast.parse(expression.strip(), mode="eval")
    return walk(tree)


class NLPModule(Module):
    name = "nlp"
    description = "language brain: Ollama → LM Studio → cloud → reflexes"

    _BACKEND_ERRORS = (
        urllib.error.URLError, OSError, ValueError, KeyError,
        IndexError, AttributeError, TypeError,
    )

    def __init__(self):
        # local first (private), cloud if a key is set, reflexes always
        self._backends = [
            OllamaBackend(), OpenAICompatBackend(), CloudBackend(), ReflexBackend(),
        ]
        self.active = self._elect_backend()

    def _elect_backend(self):
        for backend in self._backends:
            if backend.probe():
                return backend
        return self._backends[-1]  # reflex core always probes True

    def chat(self, prompt: str, history: list[tuple[str, str]] | None = None) -> str:
        history = history or []
        # walk the cascade downward from the active backend; a half-dead
        # server (probe OK, chat failing) must demote, never crash
        start = self._backends.index(self.active)
        for backend in self._backends[start:]:
            try:
                if backend is self.active or backend.probe():
                    response = backend.chat(prompt, history)
                    self.active = backend
                    return response
            except self._BACKEND_ERRORS:
                continue
        self.active = self._backends[-1]  # reflex core: local, cannot raise
        return self.active.chat(prompt, history)

    def calculate(self, expression: str) -> str:
        try:
            result = safe_calculate(expression)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
            return f"I'm afraid that expression defeats me, sir ({exc})."
        pretty = int(result) if isinstance(result, float) and result.is_integer() else result
        return f"That comes to {pretty}, sir."

    def backend_report(self) -> list[str]:
        """Availability of every backend for the status report.

        Never exposes the cloud key — only whether one is configured.
        """
        lines = []
        for backend in self._backends:
            if isinstance(backend, ReflexBackend):
                lines.append("  ✓ reflex-core  always available (offline)")
                continue
            ok = backend.probe()
            mark = "✓" if ok else "✗"
            if isinstance(backend, CloudBackend):
                detail = ("key configured" if ok else "no key set") + \
                    f" ({backend.url.split('//')[-1].split('/')[0]})"
            else:
                detail = (getattr(backend, "model", None) or
                          ("reachable" if ok else "not running"))
            lines.append(f"  {mark} {backend.name:<12} {detail}")
        lines.append(f"  → active: {self.active.name}")
        return lines

    def llm_online(self) -> bool:
        return self.active.name != "reflex-core"

    def status(self) -> ModuleStatus:
        detail = f"backend: {self.active.name}"
        if isinstance(self.active, (OllamaBackend, CloudBackend)) and self.active.model:
            detail += f" ({self.active.model})"
        return ModuleStatus(self.name, True, detail)
