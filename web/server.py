#!/usr/bin/env python3
"""JARVIS web server: the browser UI plus a small JSON API, standard library only.

    python web/server.py                 # http://localhost:8000
    PORT=10000 python web/server.py      # what a host like Render runs

Environment:
    PORT, HOST          where to listen (default 0.0.0.0:8000)
    JARVIS_TZ           time zone for times and reminders (default US Eastern)
    JARVIS_CLOUD_KEY    optional cloud LLM key, see modules/nlp.py
"""

import json
import os
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB_DIR))

from web_jarvis import handle_request, hello  # noqa: E402

MAX_BODY_BYTES = 7_500_000          # a 5 MB image is ~6.7 MB as base64
RATE_LIMIT = 40                     # requests per client per window
RATE_WINDOW_S = 60.0
INDEX_HTML = WEB_DIR / "static" / "index.html"
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; media-src 'self' blob: mediastream:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class RateLimiter:
    """Sliding window per client, so one visitor can't drain the LLM quota."""

    def __init__(self, limit: int, window_s: float):
        self.limit, self.window = limit, window_s
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:  # forget idle clients
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < self.window}
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class Handler(BaseHTTPRequestHandler):
    server_version = "JARVIS"
    sys_version = ""
    timeout = 30  # seconds a slow client may take to send its request
    limiter = RateLimiter(RATE_LIMIT, RATE_WINDOW_S)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.command} {self.path.split('?')[0]} {fmt % args}\n")

    def _client(self) -> str:
        forwarded = self.headers.get("X-Forwarded-For", "")
        return forwarded.split(",")[0].strip() or self.client_address[0]

    def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict):
        self._send(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            return self._send(HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")
        if path == "/api/hello":
            return self._json(HTTPStatus.OK, hello())
        if path in ("/", "/index.html"):
            return self._send(HTTPStatus.OK, INDEX_HTML.read_bytes(), "text/html; charset=utf-8", {
                "Content-Security-Policy": CSP,
                "Permissions-Policy": "camera=(self), microphone=(self)",
            })
        return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/jarvis":
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if not self.limiter.allow(self._client()):
            return self._json(HTTPStatus.TOO_MANY_REQUESTS,
                              {"error": "That's a lot of requests, sir. Give me a minute."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "empty request"})
        if length > MAX_BODY_BYTES:
            return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
        try:
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError):
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "request body isn't valid JSON"})
        if not isinstance(payload, dict):
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "request body must be a JSON object"})
        try:
            result = handle_request(payload)
        except Exception as exc:  # last line of defence: never leak a traceback to the page
            sys.stderr.write(f"request failed: {type(exc).__name__}: {exc}\n")
            return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"})
        return self._json(HTTPStatus.OK, result)


def make_server(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    # times, reminders and greetings follow this zone; a POSIX rule needs no tz database
    os.environ["TZ"] = os.environ.get("JARVIS_TZ") or "EST5EDT,M3.2.0,M11.1.0"
    time.tzset()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = make_server(host, port)
    print(f"JARVIS web online at http://localhost:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPowering down. Goodbye, sir.")


if __name__ == "__main__":
    main()
