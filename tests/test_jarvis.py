"""JARVIS test suite — run by loops/self_test.py until perfection."""

import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import persona
from core.memory import Memory
from core.orchestrator import Orchestrator, clean_place
from modules.ears import EarsModule
from modules.knowledge import (
    parse_ddg_payload,
    parse_weather_payload,
    parse_wiki_payload,
)
from modules.nlp import CloudBackend, ReflexBackend, safe_calculate
from modules.speech import build_say_command
from modules.system import SystemModule
from modules.vision import HAS_PIL, VisionModule


def make_orchestrator() -> Orchestrator:
    orch = Orchestrator()
    # tests must not touch the real persistent memory file
    orch.memory = Memory(path=Path(tempfile.mkdtemp()) / "memory.json")
    return orch


class TestRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orch = make_orchestrator()

    def test_intent_classification(self):
        cases = {
            "what time is it": "time",
            "give me the system vitals": "vitals",
            "weather in Tokyo": "weather",
            "who is Alan Turing?": "lookup",
            "analyze image /tmp/photo.png": "analyze_image",
            "calculate (3**4 + 19) / 4": "calculate",
            "remember that I prefer tea": "remember",
            "what do you remember": "recall",
            "voice on": "voice_on",
            "voice off": "voice_off",
            "status report": "status",
            "help": "help",
            "ponder the nature of consciousness": "chat",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(self.orch.classify(query), expected)

    def test_open_app_not_matching_plain_chat(self):
        self.assertEqual(self.orch.classify("open Safari"), "open_app")
        self.assertEqual(self.orch.classify("open up Safari"), "open_app")
        self.assertEqual(self.orch.classify("open the pod bay doors"), "chat")

    def test_agent_reported_misroutes(self):
        """Regressions from the debug-agent audits."""
        cases = {
            "what is 2+2?": "calculate",           # trailing ? broke calculate
            "what is silent hill": "lookup",        # used to mute the voice
            "what is the best battery for a drone": "lookup",  # hit vitals
            "what is the time": "time",             # went to wikipedia
            "do you remember my birthday?": "chat", # stored "my birthday?" as fact
            "weather in Boston please": "weather",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(self.orch.classify(query), expected)

    def test_webcam_intents(self):
        for query in ("look at me", "can you see me?", "take a picture",
                      "what do you see"):
            with self.subTest(query=query):
                self.assertEqual(self.orch.classify(query), "webcam")
        # a file path must still go to the image analyzer, not the webcam
        self.assertEqual(
            self.orch.classify("look at photo /tmp/x.png"), "analyze_image"
        )

    def test_camera_index_extraction(self):
        from core.orchestrator import _camera_index
        self.assertEqual(_camera_index("look at me with camera 1"), 1)
        self.assertEqual(_camera_index("take a picture on camera 2"), 2)
        self.assertIsNone(_camera_index("look at me"))

    def test_clean_place_strips_politeness(self):
        self.assertEqual(clean_place("Boston please"), "Boston")
        self.assertEqual(clean_place("Tokyo?"), "Tokyo")
        self.assertEqual(clean_place("St. John's"), "St. John's")
        self.assertIsNone(clean_place(None))
        self.assertIsNone(clean_place("  "))


class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(safe_calculate("2 + 3 * 4"), 14)
        self.assertEqual(safe_calculate("(3**4 + 19) / 4"), 25)
        self.assertEqual(safe_calculate("-7 + 2"), -5)

    def test_rejects_code_execution(self):
        for evil in ("__import__('os')", "().__class__", "print(1)", "x + 1"):
            with self.subTest(expr=evil):
                with self.assertRaises((ValueError, SyntaxError)):
                    safe_calculate(evil)

    def test_rejects_denial_of_service_exponents(self):
        for bomb in ("9**9**9", "10**10**10", f"{'9' * 120} ** 2"):
            with self.subTest(expr=bomb):
                with self.assertRaises(ValueError):
                    safe_calculate(bomb)

    def test_rejects_booleans(self):
        with self.assertRaises(ValueError):
            safe_calculate("True + 1")

    def test_rejects_pathological_depth(self):
        with self.assertRaises(ValueError):
            safe_calculate("-" * 2000 + "1")

    def test_float_overflow_answered_politely(self):
        orch = make_orchestrator()
        reply = orch.nlp.calculate("1e99**6")
        self.assertIn("defeats me", reply)

    def test_caret_rewrite_with_trailing_question_mark(self):
        orch = make_orchestrator()
        intent, response = orch.dispatch("what is 2 ^ 3?")
        self.assertEqual(intent, "calculate")
        self.assertIn("8", response)

    def test_dispatch_formats_answer(self):
        orch = make_orchestrator()
        intent, response = orch.dispatch("calculate 6 * 7")
        self.assertEqual(intent, "calculate")
        self.assertIn("42", response)


class TestMemory(unittest.TestCase):
    def test_remember_and_recall_roundtrip(self):
        mem = Memory(path=Path(tempfile.mkdtemp()) / "memory.json")
        fact = mem.remember("remember that the suit is charged")
        self.assertEqual(fact, "the suit is charged")
        reloaded = Memory(path=mem.path)
        self.assertIn("the suit is charged", reloaded.recall())

    def test_non_remember_utterance_returns_none(self):
        mem = Memory(path=Path(tempfile.mkdtemp()) / "memory.json")
        self.assertIsNone(mem.remember("what a lovely day"))

    def test_bare_remember_that_stores_nothing(self):
        mem = Memory(path=Path(tempfile.mkdtemp()) / "memory.json")
        self.assertIsNone(mem.remember("remember that"))
        self.assertEqual(mem.recall(), [])

    def test_wrong_shaped_memory_file_does_not_block_boot(self):
        for garbage in ('["x"]', "42", '{"facts": "abc"}', "{not json"):
            path = Path(tempfile.mkdtemp()) / "memory.json"
            path.write_text(garbage)
            with self.subTest(garbage=garbage):
                self.assertEqual(Memory(path=path).recall(), [])

    def test_turn_buffer_is_bounded(self):
        mem = Memory(path=Path(tempfile.mkdtemp()) / "memory.json", max_turns=4)
        for i in range(10):
            mem.add_turn("user", f"message {i}")
        self.assertEqual(len(mem.recent_turns(99)), 4)


class TestKnowledgeParsers(unittest.TestCase):
    def test_wiki_parser(self):
        self.assertEqual(
            parse_wiki_payload({"extract": "Tesla was an inventor."}),
            "Tesla was an inventor.",
        )
        self.assertIsNone(parse_wiki_payload({"extract": ""}))

    def test_ddg_parser_priority(self):
        payload = {"AbstractText": "", "Answer": "42", "Definition": "ignored"}
        self.assertEqual(parse_ddg_payload(payload), "42")
        self.assertIsNone(parse_ddg_payload({}))

    def test_ddg_parser_skips_non_string_answers(self):
        self.assertIsNone(parse_ddg_payload({"Answer": {"type": "calc"}}))

    def test_weather_parser(self):
        payload = {
            "current": {
                "temperature_2m": 21.4,
                "weather_code": 2,
                "wind_speed_10m": 12.0,
            }
        }
        report = parse_weather_payload("Boston, United States", payload)
        self.assertIn("21°C", report)
        self.assertIn("partly cloudy", report)
        self.assertIn("Boston", report)

    def test_weather_parser_handles_garbage(self):
        report = parse_weather_payload("Nowhere", {"current": {}})
        self.assertIn("corrupted", report)

    def test_weather_parser_survives_null_wind(self):
        payload = {"current": {"temperature_2m": 18.0, "weather_code": 0,
                               "wind_speed_10m": None}}
        report = parse_weather_payload("Reykjavik", payload)
        self.assertIn("18°C", report)
        self.assertNotIn("Winds", report)


class TestReflexBackend(unittest.TestCase):
    def test_known_patterns(self):
        reflex = ReflexBackend()
        self.assertIn("J.A.R.V.I.S.", reflex.chat("who are you?", []))
        self.assertTrue(len(reflex.chat("tell me a joke", [])) > 10)

    def test_fallback_mentions_ollama(self):
        reflex = ReflexBackend()
        answer = reflex.chat("expound on quantum chromodynamics", [])
        self.assertIn("llama", answer.lower())

    def test_capability_questions_get_directions(self):
        reflex = ReflexBackend()
        self.assertIn("vision module", reflex.chat("can you analyze and image", []))
        self.assertIn("listen", reflex.chat("can you hear me", []).lower())


class TestCloudBackend(unittest.TestCase):
    def test_inactive_without_key(self):
        with mock.patch.dict("os.environ", {"JARVIS_CLOUD_KEY": ""}):
            self.assertFalse(CloudBackend().probe())

    def test_active_with_key_and_defaults(self):
        env = {"JARVIS_CLOUD_KEY": "sk-test-not-real"}
        with mock.patch.dict("os.environ", env):
            backend = CloudBackend()
            self.assertTrue(backend.probe())
            self.assertIn("openrouter.ai", backend.url)
            self.assertIn("llama", backend.model.lower())

    def test_custom_endpoint_override(self):
        env = {
            "JARVIS_CLOUD_KEY": "gsk-test-not-real",
            "JARVIS_CLOUD_URL": "https://api.groq.com/openai/v1/",
            "JARVIS_CLOUD_MODEL": "llama-3.3-70b-versatile",
        }
        with mock.patch.dict("os.environ", env):
            backend = CloudBackend()
            self.assertEqual(backend.url, "https://api.groq.com/openai/v1")
            self.assertEqual(backend.model, "llama-3.3-70b-versatile")


class TestSpeech(unittest.TestCase):
    def test_say_command_construction(self):
        cmd = build_say_command("Good evening, sir")
        self.assertEqual(cmd[0], "say")
        self.assertIn("Daniel", cmd)
        self.assertEqual(cmd[-1], "Good evening, sir")

    def test_say_command_neutralizes_leading_dash(self):
        cmd = build_say_command("- o rings inspected")
        self.assertFalse(cmd[-1].startswith("-"))

    def test_wait_for_quiet_is_instant_when_nothing_spoken(self):
        from modules.speech import SpeechModule
        SpeechModule().wait_for_quiet()  # must not raise or block


class TestEars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ears = EarsModule()

    def test_status_is_coherent(self):
        s = self.ears.status()
        self.assertEqual(s.name, "ears")
        self.assertIsInstance(s.detail, str)

    def test_peak_meter(self):
        silence = b"\x00\x00" * 100
        self.assertEqual(EarsModule._peak_of(silence), 0)
        loud = silence + (1000).to_bytes(2, "little", signed=True)
        self.assertEqual(EarsModule._peak_of(loud), 1000)

    @unittest.skipUnless(
        EarsModule().available() and shutil.which("say"),
        "vosk model or macOS say unavailable",
    )
    def test_mouth_to_ears_roundtrip(self):
        """The TTS engine speaks a phrase; the STT engine must hear it."""
        wav = str(Path(tempfile.mkdtemp()) / "spoken.wav")
        phrase = "what is the weather in boston"
        subprocess.run(
            ["say", "-v", "Daniel", "--data-format=LEI16@16000",
             "-o", wav, phrase],
            check=True, capture_output=True,
        )
        heard = self.ears.transcribe_wav(wav)
        self.assertIn("weather", heard)
        self.assertIn("boston", heard)

    def test_transcribe_rejects_stereo_expectation(self):
        if not self.ears.available():
            self.skipTest("vosk model unavailable")
        bad = Path(tempfile.mkdtemp()) / "not_audio.wav"
        bad.write_bytes(b"RIFF....WAVE")
        with self.assertRaises((ValueError, EOFError, wave.Error)):
            self.ears.transcribe_wav(str(bad))


class TestHandsFree(unittest.TestCase):
    """Regression: silence must be retryable, not end hands-free mode."""

    class _StubEars:
        last_peak = 0
        last_device = "stub-mic"
        heard = ""

        def why_unavailable(self):
            return None

        def input_device_name(self):
            return "stub-mic"

        def listen(self, timeout=12.0, on_ready=None):
            return self.heard

    class _StubSpeech:
        def wait_for_quiet(self):
            pass

    def _stub_orchestrator(self, heard):
        class Orch:
            ears = self._StubEars()
            speech = self._StubSpeech()
        Orch.ears.heard = heard
        return Orch()

    def test_silence_returns_retryable_empty_string(self):
        import jarvis as entry
        self.assertEqual(entry.hear_one(self._stub_orchestrator("")), "")

    def test_speech_returns_transcript(self):
        import jarvis as entry
        self.assertEqual(
            entry.hear_one(self._stub_orchestrator("open the garage")),
            "open the garage",
        )

    def test_impossible_returns_none(self):
        import jarvis as entry
        self.assertIsNone(entry.hear_one(self._stub_orchestrator(None)))


class TestSystem(unittest.TestCase):
    def test_vitals_keys_present(self):
        stats = SystemModule().vitals()
        for key in ("cpu", "memory", "disk", "battery"):
            self.assertIn(key, stats)

    def test_time_report_mentions_sir(self):
        self.assertIn("sir", SystemModule().time_report())


@unittest.skipUnless(HAS_PIL, "Pillow not installed in this interpreter")
class TestVision(unittest.TestCase):
    def test_analyze_generated_test_card(self):
        vision = VisionModule()
        path = str(Path(tempfile.mkdtemp()) / "card.png")
        self.assertIsNotNone(vision.generate_test_card(path))
        report = vision.analyze(path)
        self.assertIn("320×200", report)
        self.assertIn("brightness", report)

    def test_missing_file(self):
        report = VisionModule().analyze("/definitely/not/here.png")
        self.assertIn("cannot find", report)

    def test_frame_face_detection_counts_not_none(self):
        from modules.vision import HAS_CV2, _detect_faces_in_frame, face_backend
        if not (HAS_CV2 and face_backend()):
            self.skipTest("no face detector available")
        import cv2
        path = str(Path(tempfile.mkdtemp()) / "card.png")
        VisionModule().generate_test_card(path)
        faces = _detect_faces_in_frame(cv2.imread(path))
        self.assertEqual(faces, 0)  # a count, not None: detector really ran


class TestPersona(unittest.TestCase):
    def test_daypart_boundaries(self):
        from datetime import datetime
        self.assertEqual(persona.daypart(datetime(2026, 7, 6, 3)), "night")
        self.assertEqual(persona.daypart(datetime(2026, 7, 6, 9)), "morning")
        self.assertEqual(persona.daypart(datetime(2026, 7, 6, 14)), "afternoon")
        self.assertEqual(persona.daypart(datetime(2026, 7, 6, 21)), "evening")

    def test_dress_attaches_source_tag(self):
        self.assertEqual(persona.dress("done", "vision"), "[vision] done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
