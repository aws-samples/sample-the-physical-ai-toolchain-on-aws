"""Unit tests for real2sim_tools/support.py (pure Python, no USD or Isaac Sim needed)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "support", Path(__file__).resolve().parents[1] / "real2sim_tools" / "support.py")
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)

# Fruits, 2026-12: a thin black mat (about 36 x 34 cm, 3 cm tall bounds) with the teal plate on it.
MAT = (-0.43, -0.09, -0.007, -0.07, 0.25, 0.025)
PLATE_ON_MAT = (-0.40, -0.05, 0.020, -0.15, 0.21, 0.050)
BANANA_BESIDE = (-0.17, -0.23, 0.000, -0.07, -0.02, 0.040)


def test_plate_rests_on_mat():
    assert support.supported_by(MAT, {"teal_plate": PLATE_ON_MAT, "yellow_banana": BANANA_BESIDE}) == ["teal_plate"]


def test_nothing_rests_on_a_free_object():
    assert support.supported_by(BANANA_BESIDE, {"teal_plate": PLATE_ON_MAT, "mat": MAT}) == []


def test_object_below_is_not_supported():
    # The mat is below the plate, so from the plate's point of view nothing rests on it.
    assert support.supported_by(PLATE_ON_MAT, {"mat": MAT}) == []


def test_object_floating_far_above_is_not_supported():
    high = (-0.40, -0.05, 0.20, -0.15, 0.21, 0.25)
    assert support.supported_by(MAT, {"lamp": high}) == []


def test_touching_footprints_do_not_count():
    edge = (-0.07, -0.09, 0.025, 0.10, 0.25, 0.06)   # shares only the mat's x edge
    assert support.xy_overlap(MAT, edge) == 0.0
    assert support.supported_by(MAT, {"tray": edge}) == []
