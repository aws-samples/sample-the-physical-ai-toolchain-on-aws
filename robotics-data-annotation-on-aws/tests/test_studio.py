"""Studio web app: full upload -> run -> results -> review flow, headless over HTTP (loopback)."""
import json
import time
import urllib.request
from pathlib import Path

from annotation.studio.server import Studio

EXAMPLE_MP4 = Path("examples/pick_place/ep_0001/main.mp4")


def _req(url, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    r = urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=headers), timeout=10)
    raw = r.read()
    return r.status, (json.loads(raw) if raw and r.headers.get("Content-Type", "").startswith("application/json") else raw)


def test_studio_upload_run_review(tmp_path):
    studio = Studio(str(tmp_path / "data"))
    studio.start_background()
    base = studio.url.rstrip("/")
    try:
        # home page serves
        assert _req(base + "/")[0] == 200

        # 1. create episode
        _, created = _req(base + "/api/episode", "POST", {
            "dataset": "uploads", "id": "ep_0001", "instruction": "pick up the cube",
            "views": [{"role": "main", "filename": "main.mp4", "is_primary": True}],
        })
        ep_dir = created["dir"]

        # 2. upload the video bytes (PUT)
        vid = EXAMPLE_MP4.read_bytes() if EXAMPLE_MP4.exists() else b"\x00" * 1024
        put = urllib.request.Request(
            base + f"/api/upload?dir={ep_dir}&filename=main.mp4", data=vid, method="PUT")
        assert urllib.request.urlopen(put, timeout=10).status == 200

        # 3. run the pipeline (mock) and wait for completion
        _req(base + "/api/run", "POST", {"dir": ep_dir})
        for _ in range(50):
            _, ds = _req(base + "/api/datasets")
            status = ds[0]["episodes"][0]["status"]
            if status in ("review", "approved"):
                break
            time.sleep(0.2)
        assert status == "review"

        # 4. see results
        _, data = _req(base + f"/api/data?dir={ep_dir}")
        assert data["episode_id"] == "ep_0001"
        assert len(data["segments"]) >= 1
        assert data["approved"] is False

        # 5. approve via review
        _, res = _req(base + f"/api/submit?dir={ep_dir}", "POST",
                      {"approved": True, "segments": data["segments"]})
        assert res["stage"] == "approved"
        _, ds = _req(base + "/api/datasets")
        assert ds[0]["episodes"][0]["status"] == "approved"
    finally:
        studio.shutdown()


def test_studio_binds_loopback(tmp_path):
    studio = Studio(str(tmp_path / "data"))
    assert studio.host == "127.0.0.1"  # never 0.0.0.0
    studio.shutdown()
