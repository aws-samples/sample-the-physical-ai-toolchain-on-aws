"""Human-in-the-loop review tests: states, auto-approve, provenance, loopback UI server."""
import json
import urllib.error
import urllib.request

import annotation.providers  # noqa: F401
import annotation.review  # noqa: F401
from annotation.pipeline.orchestrator import (
    RunConfig,
    SegmentAnnotation,
    is_exportable,
    run_episode,
)
from annotation.providers.base import Episode
from annotation.review.base import finalize
from annotation.review.local_ui import ReviewServer
from annotation.review.registry import available, get


def _ep() -> Episode:
    return Episode(id="ep_r", instruction="pick", views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


def test_backends_registered():
    assert "auto" in available()
    assert "local-ui" in available()


def test_pre_annotation_is_review_and_not_exportable():
    res = run_episode(_ep(), RunConfig())
    assert res.stage == "review"
    assert res.approved is False
    assert not is_exportable(res)


def test_auto_approve_makes_exportable_all_model_provenance():
    reviewed = get("auto").review(run_episode(_ep(), RunConfig()))
    assert reviewed.stage == "approved"
    assert reviewed.approved
    assert is_exportable(reviewed)
    assert all(v == "model" for seg in reviewed.edit_provenance for v in seg.values())


def test_human_edit_marks_provenance_human():
    res = run_episode(_ep(), RunConfig())
    first = dict(vars(res.segments[0]))
    first["caption"] = "a different caption"
    edited = [SegmentAnnotation(**first), *res.segments[1:]]
    reviewed = finalize(res, edited, approved=True)
    assert reviewed.edit_provenance[0]["caption"] == "human"
    assert reviewed.edit_provenance[0]["start_s"] == "model"


def test_rejected_not_exportable():
    res = run_episode(_ep(), RunConfig())
    reviewed = finalize(res, res.segments, approved=False, reject_reason="bad quality")
    assert reviewed.stage == "rejected"
    assert reviewed.reject_reason == "bad quality"
    assert not is_exportable(reviewed)


def test_video_served_with_range(tmp_path):
    from annotation.pipeline.orchestrator import AnnotationResult

    mp4 = tmp_path / "main.mp4"
    mp4.write_bytes(b"VIDEOBYTES" * 100)  # 1000 bytes stand-in
    res = AnnotationResult(
        episode_id="ep_v", segments=[], providers={},
        views=[{"role": "main", "uri": str(mp4), "is_primary": True}],
    )
    server = ReviewServer(res)
    server.start()
    try:
        # full GET
        full = urllib.request.urlopen(server.url + "video?role=main", timeout=5)
        assert full.status == 200
        assert len(full.read()) == 1000
        # range GET -> 206 partial
        req = urllib.request.Request(server.url + "video?role=main", headers={"Range": "bytes=0-9"})
        part = urllib.request.urlopen(req, timeout=5)
        assert part.status == 206
        assert part.read() == b"VIDEOBYTE"[:0] + b"VIDEOBYTES"[:10]
        # unknown role -> 404
        try:
            urllib.request.urlopen(server.url + "video?role=nope", timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.shutdown()


def test_local_ui_server_binds_loopback_and_roundtrips():
    res = run_episode(_ep(), RunConfig())
    server = ReviewServer(res)
    assert server.host == "127.0.0.1"  # never 0.0.0.0
    server.start()
    try:
        data = json.loads(urllib.request.urlopen(server.url + "data", timeout=5).read())
        assert data["episode_id"] == "ep_r"
        body = json.dumps({"approved": True, "segments": data["segments"]}).encode()
        req = urllib.request.Request(
            server.url + "submit", data=body, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=5)
        assert server.submission is not None
        assert server.submission["approved"] is True
    finally:
        server.shutdown()
