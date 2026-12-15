"""Frame preparation for one window: evenly spaced frames, or the same frames packed into sheets.

Extraction is lazy (nothing runs until a provider asks) and uses one ffmpeg call per window
instead of one process per frame. Frame i of a window is at valid_start_s + i / sample_hz.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from annotation.providers.base import ContactSheet, Window

# Flora caps each single-camera frame at 40,000 pixels (aspect ratio kept) before the model's own
# resizing. Contact sheets follow the paper's off-the-shelf-model setup: 320x240 letterboxed tiles
# in 4x4 grids.
MAX_FRAME_PIXELS = 40_000
TILE_W, TILE_H = 320, 240
SHEET_COLS, SHEET_ROWS = 4, 4
FFMPEG_TIMEOUT_S = 300


def _ffmpeg(args: list[str]) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; required for long-video preprocessing")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[:500]}")


def _extract(uri: str, start_s: float, length_s: float, hz: float, vf: str, out_dir: Path) -> list[Path]:
    _ffmpeg(["-ss", f"{start_s:.3f}", "-t", f"{length_s:.3f}", "-i", uri,
             "-vf", f"fps={hz:g},{vf}", "-q:v", "3", str(out_dir / "%05d.jpg")])
    return sorted(out_dir.glob("*.jpg"))


class VideoWindowFrames:
    """WindowFrames backed by a local video file."""

    def __init__(self, uri: str, window: Window, max_pixels: int = MAX_FRAME_PIXELS):
        self.uri = uri
        self.window = window
        self.max_pixels = max_pixels
        self._frames: list[tuple[float, bytes]] | None = None
        self._sheets: list[ContactSheet] | None = None

    def _time(self, i: int) -> float:
        return round(self.window.valid_start_s + i / self.window.sample_hz, 3)

    def _span(self) -> tuple[float, float]:
        w = self.window
        return w.valid_start_s, w.valid_end_s - w.valid_start_s

    def frames(self) -> list[tuple[float, bytes]]:
        if self._frames is None:
            start, length = self._span()
            # Downscale only, keep aspect ratio, even dimensions; `a` is the input aspect ratio.
            vf = f"scale='2*trunc(min(iw,sqrt({self.max_pixels}*a))/2)':-2"
            with tempfile.TemporaryDirectory() as tmp:
                paths = _extract(self.uri, start, length, self.window.sample_hz, vf, Path(tmp))
                self._frames = [(self._time(i), p.read_bytes()) for i, p in enumerate(paths)]
            if not self._frames:
                raise RuntimeError(f"no frames extracted from {self.uri} in window {self.window.index}")
        return self._frames

    def contact_sheets(self) -> list[ContactSheet]:
        if self._sheets is None:
            start, length = self._span()
            letterbox = (f"scale={TILE_W}:{TILE_H}:force_original_aspect_ratio=decrease,"
                         f"pad={TILE_W}:{TILE_H}:(ow-iw)/2:(oh-ih)/2")
            per_sheet = SHEET_COLS * SHEET_ROWS
            with tempfile.TemporaryDirectory() as tmp:
                tiles_dir, sheets_dir = Path(tmp) / "tiles", Path(tmp) / "sheets"
                tiles_dir.mkdir()
                sheets_dir.mkdir()
                tiles = _extract(self.uri, start, length, self.window.sample_hz, letterbox, tiles_dir)
                if not tiles:
                    raise RuntimeError(f"no frames extracted from {self.uri} in window {self.window.index}")
                # Second pass packs the counted tiles, so each sheet's tile times are exact.
                _ffmpeg(["-framerate", "1", "-i", str(tiles_dir / "%05d.jpg"),
                         "-vf", f"tile={SHEET_COLS}x{SHEET_ROWS}", "-q:v", "3",
                         str(sheets_dir / "%03d.jpg")])
                images = sorted(sheets_dir.glob("*.jpg"))
                times = [self._time(i) for i in range(len(tiles))]
                self._sheets = [
                    ContactSheet(image=p.read_bytes(), times_s=times[j * per_sheet:(j + 1) * per_sheet],
                                 cols=SHEET_COLS, rows=SHEET_ROWS)
                    for j, p in enumerate(images)
                ]
        return self._sheets
