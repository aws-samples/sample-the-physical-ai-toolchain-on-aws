"""Annotation Studio — a single-user, loopback web app: upload + dataset gallery + review.

This is the HF-like front door the CLI didn't give you:
  - a drag-drop **upload** page (create an episode, upload its video views),
  - a **dataset gallery** (browse datasets/episodes with status), and
  - the existing **review** screen (video + editable timeline + approve/reject).

SECURITY: binds 127.0.0.1 only. Single-user local tool; loopback is the correct private default and
needs no auth. Do NOT change the bind to 0.0.0.0 — reach a remote run via an SSH local port-forward.
All filesystem access is confined to DATA_ROOT; path params are resolved and must stay inside it.
"""
from __future__ import annotations

import json
import os
import threading
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, SegmentAnnotation, run_episode
from annotation.preprocess.config import MODES as PREPROCESS_MODES
from annotation.providers.base import Episode
from annotation.review.base import finalize

HOST = "127.0.0.1"  # loopback only — see module docstring
UI = Path(__file__).parent / "ui"

# Selectable annotation models (segmentation + captioning). Reward stays mock for now.
# GPT-6 profiles call Bedrock (cost + model access + ffmpeg required).
MODEL_PROFILES = {
    "gpt-6-astra": {
        "label": "GPT-6 Astra · Bedrock (best quality)",
        "cfg": {
            "segmentation": "bedrock:gpt-6",
            "segmentation_opts": {"model_id": "us.openai.gpt-6-astra", "num_frames": 8, "max_tokens": 3000},
            "captioning": "bedrock:gpt-6",
            "captioning_opts": {"model_id": "us.openai.gpt-6-astra", "num_frames": 2, "max_tokens": 2000},
            "reward_outcome": "mock-outcome", "reward_process": "mock-process",
        },
    },
    "gpt-6-sol": {
        "label": "GPT-6 Sol · Bedrock (cheaper)",
        "cfg": {
            "segmentation": "bedrock:gpt-6",
            "segmentation_opts": {"model_id": "us.openai.gpt-6-sol", "num_frames": 8, "max_tokens": 3000},
            "captioning": "bedrock:gpt-6",
            "captioning_opts": {"model_id": "us.openai.gpt-6-sol", "num_frames": 2, "max_tokens": 2000},
            "reward_outcome": "mock-outcome", "reward_process": "mock-process",
        },
    },
    "qwen3-vl": {
        "label": "Qwen3-VL · Bedrock (open model)",
        "cfg": {
            "segmentation": "bedrock",
            "segmentation_opts": {"model_id": "qwen.qwen3-vl-235b-a22b", "num_frames": 8, "max_tokens": 3000},
            "captioning": "bedrock",
            "captioning_opts": {"model_id": "qwen.qwen3-vl-235b-a22b", "num_frames": 2, "max_tokens": 2000},
            "reward_outcome": "mock-outcome", "reward_process": "mock-process",
        },
    },
}


class Studio:
    def __init__(self, data_root: str, providers: str | None = None, host: str = HOST, port: int = 0):
        self.root = Path(data_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = RunConfig.from_dict(
            __import__("yaml").safe_load(Path(providers).read_text()) if providers else {}
        )
        self.host = host
        self._running: set[str] = set()
        self._lock = threading.Lock()
        self._serving = False
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self.port = self._httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    # ---- path safety -------------------------------------------------------------------------
    def _safe_dir(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError("path escapes data root")
        return p

    # ---- gallery data ------------------------------------------------------------------------
    def list_datasets(self) -> list[dict]:
        out = []
        for ds in sorted(d for d in self.root.iterdir() if d.is_dir()):
            episodes = []
            for ep in sorted(e for e in ds.iterdir() if e.is_dir()):
                anno = ep / "annotation.json"
                rel = str(ep.relative_to(self.root))
                if rel in self._running:
                    status = "running"
                elif anno.exists():
                    d = json.loads(anno.read_text())
                    status = ("approved" if d.get("approved") else d.get("stage", "review"))
                elif (ep / "episode.json").exists():
                    status = "uploaded"
                else:
                    status = "empty"
                episodes.append({"id": ep.name, "dir": rel, "status": status})
            out.append({"dataset": ds.name, "episodes": episodes})
        return out

    def summary(self) -> dict:
        data = self.list_datasets()
        statuses = ["uploaded", "running", "review", "approved", "rejected", "empty"]
        totals = {s: 0 for s in statuses}
        per, ep_count = [], 0
        for ds in data:
            counts = {s: 0 for s in statuses}
            for e in ds["episodes"]:
                counts[e["status"]] = counts.get(e["status"], 0) + 1
                totals[e["status"]] = totals.get(e["status"], 0) + 1
                ep_count += 1
            n = len(ds["episodes"])
            per.append({
                "dataset": ds["dataset"], "total": n, "by_status": counts,
                "approved_pct": round(100 * counts["approved"] / n) if n else 0,
            })
        return {"datasets": len(data), "episodes": ep_count, "by_status": totals, "per_dataset": per}

    # ---- models ------------------------------------------------------------------------------
    def model_profiles(self) -> list[dict]:
        return [{"id": k, "label": v["label"]} for k, v in MODEL_PROFILES.items()]

    def cfg_for(self, model: str | None, preprocess: str | None = None) -> RunConfig:
        if model and model in MODEL_PROFILES:
            cfg = RunConfig.from_dict(MODEL_PROFILES[model]["cfg"])
            cfg.preprocess = self.cfg.preprocess  # long-video settings come from the launch config
        else:
            cfg = replace(self.cfg)  # copy, so per-run overrides never change the launch config
        if preprocess:
            cfg.preprocess = cfg.preprocess.with_overrides(mode=preprocess)
        return cfg

    # ---- run ---------------------------------------------------------------------------------
    def run_dataset(self, dataset: str, model: str | None = None, preprocess: str | None = None) -> list[str]:
        """Kick off a run for every not-yet-annotated episode in a dataset."""
        ds_dir = self._safe_dir(dataset)
        started = []
        for ep in sorted(d for d in ds_dir.iterdir() if d.is_dir()):
            rel = str(ep.relative_to(self.root))
            if (ep / "episode.json").exists() and not (ep / "annotation.json").exists() \
                    and rel not in self._running:
                threading.Thread(target=self.run_episode_dir, args=(rel, model, preprocess),
                                 daemon=True).start()
                started.append(rel)
        return started

    def run_episode_dir(self, rel: str, model: str | None = None, preprocess: str | None = None) -> None:
        ep_dir = self._safe_dir(rel)
        manifest = json.loads((ep_dir / "episode.json").read_text())
        ep = Episode(**manifest)
        with self._lock:
            self._running.add(rel)
        try:
            result = run_episode(ep, self.cfg_for(model, preprocess))  # model stages -> pre-annotation
            writer.write(result, str(ep_dir))
        finally:
            with self._lock:
                self._running.discard(rel)

    # ---- http --------------------------------------------------------------------------------
    def _handler(self):  # noqa: C901 - small router
        studio = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _page(self, name):
                self._send(200, (UI / name).read_text(), "text/html; charset=utf-8")

            def do_GET(self):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path in ("/", "/single"):
                    self._page("single.html")
                elif u.path == "/batch":
                    self._page("batch.html")
                elif u.path == "/review":
                    self._page("review.html")
                elif u.path == "/app.css":
                    self._send(200, (UI / "app.css").read_text(), "text/css; charset=utf-8")
                elif u.path == "/api/models":
                    self._send(200, json.dumps(studio.model_profiles()))
                elif u.path == "/api/summary":
                    self._send(200, json.dumps(studio.summary()))
                elif u.path == "/api/datasets":
                    self._send(200, json.dumps(studio.list_datasets()))
                elif u.path == "/api/data":
                    self._api_data(q)
                elif u.path == "/api/raw":
                    self._api_raw(q)
                elif u.path == "/api/video":
                    self._api_video(q)
                else:
                    self._send(404, b"not found")

            def do_POST(self):
                u = urlparse(self.path)
                if u.path == "/api/episode":
                    self._api_create_episode()
                elif u.path == "/api/run":
                    self._api_run()
                elif u.path == "/api/run-dataset":
                    self._api_run_dataset()
                elif u.path == "/api/submit":
                    self._api_submit(parse_qs(u.query))
                else:
                    self._send(404, b"not found")

            def do_PUT(self):
                u = urlparse(self.path)
                if u.path == "/api/upload":
                    self._api_upload(parse_qs(u.query))
                else:
                    self._send(404, b"not found")

            def _body_json(self):
                n = int(self.headers.get("Content-Length", 0))
                return json.loads(self.rfile.read(n) or b"{}")

            # --- handlers ---
            def _api_create_episode(self):
                d = self._body_json()
                try:
                    ep_dir = studio._safe_dir(f"{d['dataset']}/{d['id']}")
                except (ValueError, KeyError):
                    return self._send(400, b'{"error":"bad dataset/id"}')
                ep_dir.mkdir(parents=True, exist_ok=True)
                views = []
                for v in d.get("views", []):
                    views.append({"role": v["role"], "uri": str(ep_dir / v["filename"]),
                                  "is_primary": bool(v.get("is_primary"))})
                manifest = {"id": d["id"], "instruction": d.get("instruction"),
                            "robot_profile": d.get("robot_profile"), "fps": d.get("fps", 4.0),
                            "views": views}
                (ep_dir / "episode.json").write_text(json.dumps(manifest, indent=2))
                self._send(200, json.dumps({"dir": str(ep_dir.relative_to(studio.root))}))

            def _api_upload(self, q):
                rel = (q.get("dir") or [""])[0]
                fname = os.path.basename((q.get("filename") or [""])[0])
                if not rel or not fname:
                    return self._send(400, b'{"error":"dir and filename required"}')
                try:
                    ep_dir = studio._safe_dir(rel)
                except ValueError:
                    return self._send(400, b'{"error":"bad dir"}')
                n = int(self.headers.get("Content-Length", 0))
                (ep_dir / fname).write_bytes(self.rfile.read(n))
                self._send(200, json.dumps({"ok": True, "bytes": n}))

            def _api_run(self):
                body = self._body_json()
                rel = body.get("dir")
                if not rel:
                    return self._send(400, b'{"error":"dir required"}')
                model = body.get("model")
                preprocess = body.get("preprocess") or None
                if preprocess is not None and preprocess not in PREPROCESS_MODES:
                    return self._send(400, b'{"error":"preprocess must be auto, always or never"}')
                threading.Thread(target=studio.run_episode_dir, args=(rel, model, preprocess),
                                 daemon=True).start()
                self._send(200, json.dumps({"ok": True, "status": "running"}))

            def _api_run_dataset(self):
                body = self._body_json()
                dataset = body.get("dataset")
                if not dataset:
                    return self._send(400, b'{"error":"dataset required"}')
                preprocess = body.get("preprocess") or None
                if preprocess is not None and preprocess not in PREPROCESS_MODES:
                    return self._send(400, b'{"error":"preprocess must be auto, always or never"}')
                started = studio.run_dataset(dataset, body.get("model"), preprocess)
                self._send(200, json.dumps({"ok": True, "started": started}))

            def _api_data(self, q):
                rel = (q.get("dir") or [""])[0]
                try:
                    ep_dir = studio._safe_dir(rel)
                    result = writer.load(str(ep_dir))
                except (ValueError, FileNotFoundError):
                    return self._send(404, b'{"error":"no annotation"}')
                self._send(200, json.dumps({
                    "episode_id": result.episode_id, "stage": result.stage,
                    "approved": result.approved, "providers": result.providers,
                    "views": result.views, "segments": [vars(s) for s in result.segments],
                }))

            def _api_raw(self, q):
                rel = (q.get("dir") or [""])[0]
                try:
                    ep_dir = studio._safe_dir(rel)
                except ValueError:
                    return self._send(400, b'{"error":"bad dir"}')
                anno = ep_dir / "annotation.json"
                if not anno.exists():
                    return self._send(404, b'{"error":"no annotation"}')
                self._send(200, anno.read_text())  # stored labelled-data format, verbatim

            def _api_video(self, q):
                rel = (q.get("dir") or [""])[0]
                role = (q.get("role") or [""])[0]
                try:
                    ep_dir = studio._safe_dir(rel)
                    result = writer.load(str(ep_dir))
                except (ValueError, FileNotFoundError):
                    return self._send(404, b"no episode")
                path = None
                for v in result.views:
                    if v.get("role") == role:
                        uri = v.get("uri", "")
                        if uri and not uri.startswith(("s3://", "http")) and os.path.isfile(uri):
                            path = uri
                _serve_range(self, path)

            def _api_submit(self, q):
                rel = (q.get("dir") or [""])[0]
                payload = self._body_json()
                try:
                    ep_dir = studio._safe_dir(rel)
                    result = writer.load(str(ep_dir))
                except (ValueError, FileNotFoundError):
                    return self._send(404, b'{"error":"no episode"}')
                edited = [SegmentAnnotation(**s) for s in payload.get("segments", [])] or result.segments
                final = finalize(result, edited, approved=bool(payload.get("approved")),
                                 reject_reason=payload.get("reject_reason"))
                writer.write(final, str(ep_dir))
                self._send(200, json.dumps({"ok": True, "stage": final.stage}))

        return H

    def serve_forever(self):
        self._serving = True
        self._httpd.serve_forever()

    def start_background(self):
        self._serving = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def shutdown(self):
        # shutdown() blocks forever if serve_forever was never started, so guard it.
        if self._serving:
            self._httpd.shutdown()
            self._serving = False
        self._httpd.server_close()


def _serve_range(handler, path):
    """Serve a local mp4 with HTTP range support (for seeking), or 404."""
    if not path or not os.path.isfile(path):
        handler._send(404, b"no video")
        return
    size = os.path.getsize(path)
    rng = handler.headers.get("Range")
    if rng and rng.startswith("bytes="):
        spec = rng[6:].split("-")
        start = int(spec[0]) if spec[0] else 0
        end = int(spec[1]) if len(spec) > 1 and spec[1] else size - 1
        end = min(end, size - 1)
        start = min(start, end)
        handler.send_response(206)
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        handler.send_header("Content-Length", str(end - start + 1))
        handler.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            handler.wfile.write(f.read(end - start + 1))
    else:
        handler.send_response(200)
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Length", str(size))
        handler.end_headers()
        with open(path, "rb") as f:
            handler.wfile.write(f.read())


def launch(data_root: str, providers: str | None = None, open_browser: bool = True) -> None:
    studio = Studio(data_root, providers=providers)
    print(f"[studio] http://{studio.host}:{studio.port}/  (data root: {studio.root}, loopback only)")
    if open_browser:
        try:
            webbrowser.open(studio.url)
        except Exception:
            pass
    try:
        studio.serve_forever()
    except KeyboardInterrupt:
        studio.shutdown()
