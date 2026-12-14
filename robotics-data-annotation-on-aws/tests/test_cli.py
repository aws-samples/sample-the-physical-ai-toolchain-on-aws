"""CLI tests: serial and parallel batch runs over a multi-episode dataset (mock providers)."""
import json

from annotation.cli import main


def _make_dataset(root, n):
    for i in range(n):
        d = root / f"ep_{i:03d}"
        d.mkdir(parents=True)
        (d / "episode.json").write_text(json.dumps({
            "id": f"ep_{i:03d}",
            "instruction": "pick up the cube",
            "views": [{"role": "main", "uri": "missing.mp4", "is_primary": True}],
        }))


def _assert_all_exported(out, n):
    for i in range(n):
        anno = json.loads((out / f"ep_{i:03d}" / "annotation.json").read_text())
        assert anno["approved"] is True
        assert anno["stage"] == "approved"


def test_batch_serial(tmp_path):
    ds, out = tmp_path / "ds", tmp_path / "out"
    _make_dataset(ds, 3)
    rc = main(["run", "--dataset", str(ds), "--out", str(out)])
    assert rc == 0
    _assert_all_exported(out, 3)


def test_batch_parallel(tmp_path):
    ds, out = tmp_path / "ds", tmp_path / "out"
    _make_dataset(ds, 5)
    rc = main(["run", "--dataset", str(ds), "--out", str(out), "--workers", "4"])
    assert rc == 0
    _assert_all_exported(out, 5)
