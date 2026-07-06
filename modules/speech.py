"""Speech module — text-to-speech through macOS's built-in `say`.

Zero dependencies: the OS ships a full TTS engine. Voice defaults to
Daniel, the most butler-adjacent voice Apple offers.
"""

import platform
import shutil
import subprocess

from .base import Module, ModuleStatus

PREFERRED_VOICE = "Daniel"


def build_say_command(text: str, voice: str = PREFERRED_VOICE) -> list[str]:
    """Pure function so tests can verify the command without speaking.

    Leading dashes are stripped so a reply beginning "- item" can't be
    parsed by `say` as a command-line option.
    """
    return ["say", "-v", voice, text.lstrip("- \t") or "silence"]


class SpeechModule(Module):
    name = "speech"
    description = "text-to-speech via macOS `say` (voice: Daniel)"

    def __init__(self):
        self.enabled = False
        self._last_proc: subprocess.Popen | None = None
        self._available = (
            platform.system() == "Darwin" and shutil.which("say") is not None
        )

    def available(self) -> bool:
        return self._available

    def set_enabled(self, on: bool) -> str:
        if on and not self._available:
            return "Vocal cords unavailable on this platform, sir."
        self.enabled = on
        return (
            "Voice online. You should be hearing me now, sir."
            if on
            else "Reverting to silent running, sir."
        )

    def speak(self, text: str) -> None:
        """Fire-and-forget; never blocks the REPL loop."""
        if not (self.enabled and self._available):
            return
        try:
            self._last_proc = subprocess.Popen(
                build_say_command(text),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._available = False

    def wait_for_quiet(self, timeout: float = 60) -> None:
        """Block until the current utterance finishes.

        Hands-free mode must call this before listening, or the
        microphone hears JARVIS answering himself.
        """
        if self._last_proc is not None and self._last_proc.poll() is None:
            try:
                self._last_proc.wait(timeout)
            except subprocess.TimeoutExpired:
                pass

    def status(self) -> ModuleStatus:
        if not self._available:
            return ModuleStatus(self.name, False, "no TTS engine on this platform")
        state = "voice ON" if self.enabled else "voice off (say 'voice on')"
        return ModuleStatus(self.name, True, f"macOS `say`, {state}")
