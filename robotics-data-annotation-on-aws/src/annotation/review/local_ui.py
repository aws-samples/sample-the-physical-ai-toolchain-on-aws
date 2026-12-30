"""Local review UI backend — a loopback web app for human review/correction.

SECURITY: the server binds to 127.0.0.1 (loopback) only. This is a personal, single-user dev
tool; loopback is the correct private default and needs no auth. Do not change the bind to
0.0.0.0 — to reach it from another machine, use an SSH local port-forward, not a wider bind.
"""
from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from annotation.pipeline.orchestrator import AnnotationResult, SegmentAnnotation
from annotation.review.base import finalize

HOST = "127.0.0.1"  # loopback only — see module docstring
UI_HTML = Path(__file__).parent / "ui" / "review.html"


def result_to_dict(result: AnnotationResult) -> dict:
    return {
        "episode_id": result.episode_id,
        "stage": result.stage,
        "providers": result.providers,
        "views": result.views,
        "segments": [vars(s) for s in result.segments],
    }


class ReviewServer:
    """Serves the review UI for one episode and captures the human's submission."""

    def __init__(self, result: AnnotationResult, host: str = HOST, port: int = 0):
        self.result = result
        self.host = host
        self.submission: dict | None = None
        self._event = threading.Event()
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self.port = self._httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def video_path(self, role: str) -> str | None:
        """Resolve a role to a LOCAL mp4 path, only if it's in this episode's views.

        Path safety: we never serve an arbitrary path from the query — only a uri that the
        episode itself declared, and only when it's a local file that exists. s3:// is skipped
        (the cloud review path serves video differently).
        """
        for v in self.result.views:
            if v.get("role") == role:
                uri = v.get("uri", "")
                if uri and not uri.startswith(("s3://", "http://", "https://")) and os.path.isfile(uri):
                    return uri
                return None
        return None

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence access logs
                pass

            def _send(self, code: int, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/":
                    self._send(200, UI_HTML.read_text(), "text/html; charset=utf-8")
                elif path == "/data":
                    self._send(200, json.dumps(result_to_dict(server.result)))
                elif path == "/video":
                    role = (parse_qs(parsed.query).get("role") or [""])[0]
                    self._serve_video(server.video_path(role))
                else:
                    self._send(404, b"not found")

            def _serve_video(self, file_path):
                if not file_path or not os.path.isfile(file_path):
                    self._send(404, b"no video for this view")
                    return
                size = os.path.getsize(file_path)
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[len("bytes="):].split("-")
                    start = int(spec[0]) if spec[0] else 0
                    end = int(spec[1]) if len(spec) > 1 and spec[1] else size - 1
                    end = min(end, size - 1)
                    start = min(start, end)
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        self.wfile.write(f.read(length))
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with open(file_path, "rb") as f:
                        self.wfile.write(f.read())

            def do_POST(self):
                if urlparse(self.path).path != "/submit":
                    self._send(404, b"not found")
                    return
                length = int(self.headers.get("Content-Length", 0))
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    self._send(400, b'{"error":"bad json"}')
                    return
                server.submission = payload
                server._event.set()
                self._send(200, json.dumps({"ok": True}))

        return Handler

    def start(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> dict | None:
        self._event.wait(timeout)
        return self.submission

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class LocalUIReview:
    name = "local-ui"

    def __init__(self, host: str = HOST, timeout: float | None = None, open_browser: bool = True):
        self.host = host
        self.timeout = timeout
        self.open_browser = open_browser

    def review(self, result: AnnotationResult) -> AnnotationResult:
        if result.error:  # nothing to review on a failed episode
            return result
        server = ReviewServer(result, host=self.host)
        server.start()
        print(f"[review] open {server.url} to review '{result.episode_id}' (loopback only; Ctrl-C to skip)")
        if self.open_browser:
            try:
                webbrowser.open(server.url)
            except Exception:
                pass
        try:
            payload = server.wait(self.timeout)
        finally:
            server.shutdown()

        if not payload:  # no submission -> stays in review, export remains gated
            return result
        edited = [SegmentAnnotation(**s) for s in payload.get("segments", [])] or result.segments
        return finalize(
            result,
            edited,
            approved=bool(payload.get("approved")),
            reject_reason=payload.get("reject_reason"),
        )
