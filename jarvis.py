#!/usr/bin/env python3
"""J.A.R.V.I.S. — Just A Rather Very Intelligent System.

Entry point: boot sequence, then the main REPL loop.

    python3 jarvis.py            interactive session
    python3 jarvis.py --demo     scripted capability demonstration
    python3 jarvis.py --listen   hands-free: speak, he answers, repeat
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import persona
from core.orchestrator import Orchestrator

BANNER = r"""
       ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
       ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
       ██║███████║██████╔╝██║   ██║██║███████╗
  ██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
  ╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
   ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
   Just A Rather Very Intelligent System v2.0
"""

DEMO_SCRIPT = [
    "hello jarvis",
    "status report",
    "what time is it",
    "system vitals",
    "calculate (3**4 + 19) / 4",
    "remember that the arc reactor prototype is in the garage",
    "what do you remember",
    "weather in Boston",
    "who is Nikola Tesla",
    "tell me a joke",
]


def boot(orchestrator: Orchestrator) -> None:
    print(BANNER)
    print("  Initializing modules…")
    for module in orchestrator.modules:
        s = module.status()
        light = "●" if s.online else "○"
        print(f"    {light} {s.name:<10} {s.detail}")
    print(f"\n  {persona.greeting()}\n")


def converse(orchestrator: Orchestrator, query: str) -> str:
    intent, response = orchestrator.dispatch(query)
    source = "nlp" if intent == "chat" else intent
    orchestrator.speech.speak(response.split("\n")[0])
    return persona.dress(response, source)


def run_demo(orchestrator: Orchestrator) -> None:
    for query in DEMO_SCRIPT:
        print(f"you › {query}")
        print(f"{converse(orchestrator, query)}\n")


def hear_one(orchestrator: Orchestrator) -> str | None:
    """Capture one spoken utterance, echoing what was heard.

    Returns the transcript, "" when nothing intelligible was heard
    (retryable — hands-free mode keeps listening), or None when
    listening is genuinely impossible (hands-free mode falls back
    to typed input).
    """
    ears = orchestrator.ears
    reason = ears.why_unavailable()
    if reason is not None:
        print(f"My ears are out of commission, sir — {reason}.\n")
        return None
    orchestrator.speech.wait_for_quiet()  # don't listen to my own voice
    heard = ears.listen(
        on_ready=lambda: print(
            f"… listening via “{ears.input_device_name()}” — speak now …"
        )
    )
    if heard is None:
        print("No microphone available, sir. Check the mic permission "
              "for your terminal in System Settings → Privacy & Security "
              "→ Microphone.\n")
        return None
    if not heard:
        if ears.last_peak < 500:
            print(f"Dead silence on “{ears.last_device}”, sir — if that's "
                  "not the mic you're speaking into, switch the input "
                  "device in System Settings → Sound → Input.\n")
        else:
            print("I heard sound but couldn't make out words, sir — "
                  "a little closer to the microphone, perhaps.\n")
        return ""  # transient: worth listening again
    print(f"you (spoken) › {heard}")
    return heard


def repl(orchestrator: Orchestrator, hands_free: bool = False) -> None:
    farewells = {"exit", "quit", "goodbye", "power down", "stop listening"}
    while True:  # the main loop — runs until dismissed
        if hands_free:
            query = hear_one(orchestrator)
            if query is None:
                hands_free = False  # ears unusable — fall back to typing
                continue
            if not query:
                continue  # silence is retryable — keep listening
        else:
            try:
                query = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nPowering down. Goodbye, sir.")
                break
        if not query:
            continue
        if query.lower().strip(".!?") in farewells:
            print("Powering down. Goodbye, sir.")
            break
        if query.lower() in {"listen", "voice input"}:
            query = hear_one(orchestrator)
            if not query:
                continue
        try:
            print(converse(orchestrator, query) + "\n")
        except KeyboardInterrupt:
            print("\nInterrupted. As you wish, sir.\n")
        except Exception as exc:  # a module fault must not kill the session
            print(f"A transient fault in my circuits, sir "
                  f"({type(exc).__name__}: {exc}). Carrying on.\n")


def main() -> None:
    orchestrator = Orchestrator()
    boot(orchestrator)
    if "--demo" in sys.argv:
        run_demo(orchestrator)
    else:
        hands_free = "--listen" in sys.argv
        if hands_free:
            orchestrator.speech.set_enabled(True)  # spoken replies too
        repl(orchestrator, hands_free=hands_free)


if __name__ == "__main__":
    main()
