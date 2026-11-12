"""Tests for the web adapter (web/web_jarvis.py) and server (web/server.py)."""

import base64
import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "web"))

import server  # noqa: E402
import web_jarvis  # noqa: E402
from modules.vision import HAS_PIL  # noqa: E402

NO_CLOUD = {k: v for k, v in os.environ.items() if k != "JARVIS_CLOUD_KEY"}


def ask(message, state=None, **extra):
    with mock.patch.dict(os.environ, NO_CLOUD, clear=True):
        return web_jarvis.handle_request({"message": message, "state": state or {}, **extra})


def png_data_url(size=(64, 48)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, "#3366aa").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class WebAdapterTests(unittest.TestCase):
    def test_memory_round_trips_through_browser_state(self):
        first = ask("remember that the arc reactor is in the garage")
        self.assertIn("the arc reactor is in the garage", first["state"]["facts"])
        self.assertEqual(first["module"], "memory")
        second = ask("what do you remember", first["state"])
        self.assertIn("arc reactor", second["reply"])

    def test_visitors_do_not_share_data(self):
        ask("remember that my password hint is mark 42")
        other = ask("what do you remember")
        self.assertNotIn("mark 42", other["reply"])
        self.assertEqual(other["state"]["facts"], [])

    def test_tasks_flow(self):
        state = ask("add task polish the suit")["state"]
        listed = ask("list tasks", state)
        self.assertIn("polish the suit", listed["reply"])
        done = ask("complete task 1", listed["state"])
        self.assertEqual(done["state"]["tasks"][0]["status"], "done")
        self.assertEqual(done["module"], "tasks")

    def test_notes_and_turns_are_kept(self):
        result = ask("take note the reactor hums at 3kHz")
        self.assertEqual(len(result["state"]["notes"]), 1)
        self.assertEqual(result["state"]["turns"][-2], ["user", "take note the reactor hums at 3kHz"])

    def test_calculator_routes_to_nlp(self):
        result = ask("calculate (3^4 + 19) / 4")
        self.assertIn("25", result["reply"])
        self.assertEqual(result["module"], "nlp")

    def test_launching_apps_is_disabled(self):
        with mock.patch("subprocess.run") as run:
            result = ask("open Safari")
        run.assert_not_called()
        self.assertIn("own machine", result["reply"])

    def test_file_access_is_limited_to_the_repo(self):
        for path in ("/etc/passwd", "../../etc/passwd", "~/.ssh/id_rsa.txt", ".gitignore",
                     "data/last_selftest.json"):
            reply = ask(f"read file {path}")["reply"]
            self.assertIn("my own source files", reply, path)
            self.assertNotIn("root:", reply)

    def test_reads_and_explains_own_source(self):
        self.assertIn("J.A.R.V.I.S.", ask("read file README.md")["reply"])
        explained = ask("explain code jarvis.py")
        self.assertIn("Code analysis of jarvis.py", explained["reply"])
        self.assertEqual(explained["module"], "files")
        self.assertIn("no file called", ask("read file nope.md")["reply"])

    def test_device_commands_become_browser_actions(self):
        self.assertEqual(ask("look at me")["action"], "camera")
        self.assertEqual(ask("voice on")["action"], "voice_on")
        self.assertEqual(ask("voice off")["action"], "voice_off")
        self.assertEqual(ask("listen")["action"], "listen")
        self.assertEqual(ask("analyze image photo.png")["action"], "upload")
        self.assertIsNone(ask("what time is it")["action"])

    def test_help_describes_the_web_version(self):
        reply = ask("help")["reply"]
        self.assertIn("paperclip", reply)
        self.assertNotIn("open Safari", reply)

    def test_offline_chat_has_no_desktop_advice(self):
        reply = ask("explain the theory of relativity in depth")["reply"]
        self.assertNotIn("ollama", reply.lower())

    def test_malformed_state_is_tolerated(self):
        state = {"facts": ["ok", 3, None, {"x": 1}], "tasks": [{"status": "open"}, "junk", {"text": "real", "due": "soon"}],
                 "notes": [{"text": 5}, {"text": "fine"}], "turns": [["system", "x"], ["user", "hi"], "bad"]}
        result = ask("list tasks", state)
        self.assertIn("real", result["reply"])
        self.assertEqual(result["state"]["facts"], ["ok"])
        self.assertEqual([n["text"] for n in result["state"]["notes"]], ["fine"])
        self.assertIsNone(result["state"]["tasks"][0]["due"])

    @unittest.skipUnless(HAS_PIL, "Pillow not installed")
    def test_image_upload_is_analyzed(self):
        result = ask("analyze image", image=png_data_url(), kind="upload")
        self.assertIn("Analysis of upload.png", result["reply"])
        self.assertIn("64×48", result["reply"])
        self.assertEqual(result["module"], "vision")

    @unittest.skipUnless(HAS_PIL, "Pillow not installed")
    def test_camera_photo_is_labeled(self):
        result = ask("look at me", image=png_data_url(), kind="camera")
        self.assertIn("browser's camera", result["reply"])
        self.assertEqual(result["intent"], "webcam")

    def test_bad_images_are_rejected_politely(self):
        for bad in ("not a data url", "data:image/png;base64,!!!!", "data:text/html;base64,PGgxPg==",
                    "data:image/png;base64," + base64.b64encode(b"not really a png").decode()):
            reply = ask("analyze image", image=bad)["reply"]
            self.assertIn("couldn't read that image", reply, bad)

    def test_hello_reports_all_modules(self):
        with mock.patch.dict(os.environ, NO_CLOUD, clear=True):
            report = web_jarvis.hello()
        self.assertEqual(len(report["modules"]), 9)
        self.assertEqual(report["brain"], "reflex-core")
        self.assertTrue(report["greeting"])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.make_server("127.0.0.1", 0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        server.Handler.limiter = server.RateLimiter(server.RATE_LIMIT, server.RATE_WINDOW_S)
        server.sys.stderr = io.StringIO()  # keep request logs out of the test output
        self.addCleanup(setattr, server.sys, "stderr", sys.__stderr__)

    def request(self, path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read()

    def test_health_and_index(self):
        self.assertEqual(self.request("/healthz")[0], 200)
        status, headers, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"J.A.R.V.I.S.", body)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])

    def test_api_round_trip(self):
        with mock.patch.dict(os.environ, NO_CLOUD, clear=True):
            status, _, body = self.request("/api/jarvis", {"message": "calculate 6*7", "state": {}})
        self.assertEqual(status, 200)
        self.assertIn("42", json.loads(body)["reply"])

    def test_hello_endpoint(self):
        status, _, body = self.request("/api/hello")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["modules"]), 9)

    def test_rejects_bad_requests(self):
        self.assertEqual(self.request("/nope")[0], 404)
        self.assertEqual(self.request("/api/jarvis", raw=b"{not json")[0], 400)
        self.assertEqual(self.request("/api/jarvis", raw=b"[1, 2]")[0], 400)
        self.assertEqual(self.request("/../web/server.py")[0], 404)

    def test_rate_limit(self):
        server.Handler.limiter = server.RateLimiter(2, 60)
        codes = [self.request("/api/jarvis", {"message": "hello"})[0] for _ in range(3)]
        self.assertEqual(codes, [200, 200, 429])


if __name__ == "__main__":
    unittest.main()
