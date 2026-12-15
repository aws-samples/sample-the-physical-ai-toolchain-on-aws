"""Frame sampling for video-based providers.

Extracts N evenly-spaced JPEG frames from a segment's time window using ffmpeg. Kept small and
injectable so providers can be tested with a fake sampler (no ffmpeg, no real video).
"""
from __future__ import annotations

import shutil
import subprocess


def probe_duration(uri: str) -> float | None:
    """Return the video's duration in seconds via ffprobe, or None if unavailable."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", uri],
            capture_output=True, text=True,
        )
        return float(out.stdout.strip())
    except (ValueError, OSError):
        return None


def _plan_times(uri: str, start_s: float, end_s: float, n: int) -> list[float]:
    """Clamp [start_s, end_s] to the clip and return n evenly-spaced sample timestamps."""
    dur = probe_duration(uri)
    if dur and dur > 0:
        start_s = min(max(0.0, start_s), dur)
        end_s = min(max(start_s, end_s), dur)
        # Degenerate window (ran past the clip end): sample across the whole clip instead.
        if end_s - start_s < 0.2:
            start_s, end_s = 0.0, dur
    window = max(0.0, end_s - start_s)
    return [start_s + (window * (i + 0.5) / n if window > 0 else 0.0) for i in range(n)]


def _extract(uri: str, t: float) -> bytes | None:
    proc = subprocess.run(
        ["ffmpeg", "-ss", f"{t:.3f}", "-i", uri, "-frames:v", "1",
         "-f", "image2", "-c:v", "mjpeg", "-loglevel", "error", "pipe:1"],
        capture_output=True,
    )
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def sample_frames_with_times(uri: str, start_s: float, end_s: float, n: int = 4) -> list[tuple[float, bytes]]:
    """Return up to n (timestamp, JPEG-bytes) pairs sampled evenly across [start_s, end_s]."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; required for video frame sampling")
    pairs: list[tuple[float, bytes]] = []
    for t in _plan_times(uri, start_s, end_s, n):
        data = _extract(uri, t)
        if data:
            pairs.append((round(t, 3), data))
    if not pairs:
        raise RuntimeError(f"no frames extracted from {uri} in [{start_s}, {end_s}]")
    return pairs


def sample_frames(uri: str, start_s: float, end_s: float, n: int = 4) -> list[bytes]:
    """Return up to n JPEG frames sampled evenly across [start_s, end_s] of a local video."""
    return [data for _, data in sample_frames_with_times(uri, start_s, end_s, n)]
