"""Ears module — speech-to-text, fully offline.

Vosk (open-source Kaldi runtime) with a small English model does the
recognition; sounddevice captures the microphone. No audio ever leaves
the machine. Both libraries import lazily — boot pays nothing.
"""

import importlib.util
import json
import queue
import time
import wave
from pathlib import Path

from .base import Module, ModuleStatus

MODEL_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "models" / "vosk-small-en"
)
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000

HAS_MIC = importlib.util.find_spec("sounddevice") is not None
HAS_VOSK = importlib.util.find_spec("vosk") is not None

_vosk = None
_sounddevice = None


def _vk():
    global _vosk
    if _vosk is None:
        import vosk
        vosk.SetLogLevel(-1)  # silence kaldi's boot chatter
        _vosk = vosk
    return _vosk


def _sd():
    global _sounddevice
    if _sounddevice is None:
        import sounddevice
        _sounddevice = sounddevice
    return _sounddevice


class EarsModule(Module):
    name = "ears"
    description = "offline speech-to-text (Vosk small English model)"

    def __init__(self):
        self._model = None  # lazy: loading takes ~1s, only pay when used
        self.last_device = None  # diagnostics for "I heard silence" cases
        self.last_peak = 0

    def available(self) -> bool:
        return HAS_VOSK and MODEL_DIR.is_dir()

    def why_unavailable(self) -> str | None:
        """Human-readable reason listening can't work, or None if it can."""
        if not HAS_VOSK:
            return "vosk is not installed (pip install vosk)"
        if not MODEL_DIR.is_dir():
            return "the speech model is missing (run setup.sh)"
        if not HAS_MIC:
            return "sounddevice is not installed (pip install sounddevice)"
        return None

    def _load_model(self):
        if self._model is None:
            self._model = _vk().Model(str(MODEL_DIR))
        return self._model

    def input_device_name(self) -> str:
        if not HAS_MIC:
            return "none"
        try:
            return _sd().query_devices(kind="input")["name"]
        except Exception:  # PortAudioError, import failure, missing device
            return "unknown"

    @staticmethod
    def _peak_of(chunk: bytes) -> int:
        # max |sample| of 16-bit little-endian PCM, stdlib only
        peak = 0
        for i in range(0, len(chunk) - 1, 2):
            sample = int.from_bytes(chunk[i:i + 2], "little", signed=True)
            if abs(sample) > peak:
                peak = abs(sample)
        return peak

    def transcribe_wav(self, path: str) -> str:
        """Transcribe a 16-bit mono PCM WAV file (also used by the tests)."""
        if not self.available():
            return ""
        with wave.open(path, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise ValueError("expected 16-bit mono PCM WAV")
            rec = _vk().KaldiRecognizer(self._load_model(), wf.getframerate())
            while True:
                data = wf.readframes(BLOCK_SIZE)
                if not data:
                    break
                rec.AcceptWaveform(data)
        return json.loads(rec.FinalResult()).get("text", "").strip()

    def listen(self, timeout: float = 12.0, on_ready=None) -> str | None:
        """Capture one utterance from the microphone.

        `on_ready` fires once the mic stream is actually open — print the
        "speak now" prompt there, or the first words get lost while the
        model loads.

        Returns the transcript, "" if only silence was heard, or None
        when listening isn't possible on this machine. Never raises:
        find_spec can say a library exists yet its import still fail
        (e.g. sounddevice without PortAudio), and a corrupt model dir
        makes vosk throw bare Exceptions.
        """
        if not (self.available() and HAS_MIC):
            return None
        try:
            return self._listen(timeout, on_ready)
        except Exception:
            return None

    def _listen(self, timeout: float, on_ready) -> str | None:
        rec = _vk().KaldiRecognizer(self._load_model(), SAMPLE_RATE)
        audio: queue.Queue[bytes] = queue.Queue()
        self.last_device = self.input_device_name()
        self.last_peak = 0
        sd = _sd()

        def on_audio(indata, frames, time_info, status):
            audio.put(bytes(indata))

        try:
            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                dtype="int16",
                channels=1,
                callback=on_audio,
            )
        except (sd.PortAudioError, OSError):
            return None  # no input device / mic permission denied

        deadline = time.monotonic() + timeout
        with stream:
            if on_ready is not None:
                on_ready()
            while time.monotonic() < deadline:
                try:
                    chunk = audio.get(timeout=0.25)
                except queue.Empty:
                    continue
                self.last_peak = max(self.last_peak, self._peak_of(chunk))
                # vosk's endpointer returns True at the end of an utterance
                if rec.AcceptWaveform(chunk):
                    text = json.loads(rec.Result()).get("text", "").strip()
                    if text:
                        return text
        return json.loads(rec.FinalResult()).get("text", "").strip()

    def status(self) -> ModuleStatus:
        if not HAS_VOSK:
            return ModuleStatus(self.name, False, "vosk not installed")
        if not MODEL_DIR.is_dir():
            return ModuleStatus(self.name, False, "speech model missing (run setup.sh)")
        if not HAS_MIC:
            return ModuleStatus(
                self.name, True, "model ready, but no microphone library"
            )
        return ModuleStatus(
            self.name, True, "vosk-small-en ready (say 'listen')"
        )
