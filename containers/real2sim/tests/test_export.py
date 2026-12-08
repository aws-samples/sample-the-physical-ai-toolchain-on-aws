"""End-to-end tests for real2sim_tools/compose.py and export.py on a tiny SimFoundry-shaped scene.

Needs OpenUSD's Python bindings (no GPU, no Isaac Sim):

    uv run --no-project --python 3.12 --with pytest --with pillow --with usd-core pytest containers/real2sim/tests -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "real2sim_tools"


def make_asset(path: Path, model: str):
    """An object USD shaped like SimFoundry's stage-13 output."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{model}").GetPrim()
    stage.SetDefaultPrim(root)
    looks = UsdGeom.Scope.Define(stage, f"/{model}/Looks")
    vray = UsdShade.Material.Define(stage, f"/{model}/Looks/OmniGibsonVRayMtl")
    pbr = UsdShade.Material.Define(stage, f"/{model}/Looks/obj_{model}_link_textured_mesh_pbr")
    for mat, mdl in ((vray, "omnigibson_vray_mtl.mdl"), (pbr, "OmniPBR.mdl")):
        sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
        sh.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(mdl))
        sh.GetPrim().CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("../material/albedo.png"))
    link = UsdGeom.Xform.Define(stage, f"/{model}/link_textured_mesh").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link)
    UsdPhysics.MassAPI.Apply(link).CreateMassAttr(0.2)
    visuals = UsdGeom.Xform.Define(stage, f"/{model}/link_textured_mesh/visuals").GetPrim()
    vis = UsdGeom.Mesh.Define(stage, f"/{model}/link_textured_mesh/visuals/mesh")
    vis.CreatePointsAttr([(-0.05, -0.05, -0.02), (0.05, -0.05, -0.02), (0.05, 0.05, 0.02), (-0.05, 0.05, 0.02)])
    vis.CreateFaceVertexCountsAttr([4]); vis.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(visuals).Bind(vray)
    UsdShade.MaterialBindingAPI.Apply(vis.GetPrim())
    vis.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(f"/{model}/Looks/material_0")])
    col = UsdGeom.Mesh.Define(stage, f"/{model}/link_textured_mesh/collisions/c0")
    col.CreatePointsAttr([(-0.05, -0.05, -0.02), (0.05, -0.05, -0.02), (0.05, 0.05, 0.02)])
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()


@pytest.fixture
def scene(tmp_path):
    """output/<scene>/ with s13_usd/objects (2 objects) and s14_og/reconstructed_og_scene.json."""
    root = tmp_path / "fruits"
    init, registry = {"robot0": {"args": {"name": "robot0"}}}, {}
    for i, (cat, model, pos) in enumerate([("red_apple", "aaaaaa", [0.1, 0.0, 0.02]),
                                           ("teal_plate", "bbbbbb", [-0.2, 0.1, 0.01])]):
        d = root / "s13_usd" / "objects" / cat / model
        (d / "usd").mkdir(parents=True); (d / "material").mkdir()
        (d / "material" / "albedo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        make_asset(d / "usd" / f"{model}.usd", model)
        init[f"iter_{i}"] = {"args": {"name": f"iter_{i}", "category": cat, "model": model, "scale": [1, 1, 1]}}
        registry[f"iter_{i}"] = {"root_link": {"pos": pos, "ori": [0.0, 0.0, 0.7071068, 0.7071068]}}
    (root / "s14_og").mkdir(parents=True)
    (root / "s14_og" / "reconstructed_og_scene.json").write_text(json.dumps(
        {"objects_info": {"init_info": init}, "state": {"registry": {"object_registry": registry}}}))
    return root


def test_compose_poses_and_target(scene, tmp_path):
    out = tmp_path / "composed"
    r = subprocess.run([sys.executable, str(TOOLS / "compose.py"), "--scene-dir", str(scene), "--out", str(out),
                        "--target", "apple"], capture_output=True, text=True, check=True)
    assert "TARGET_PRIM=red_apple" in r.stdout
    stage = Usd.Stage.Open(str(out / "scene.usda"))
    apple = stage.GetPrimAtPath("/Scene/red_apple")
    assert apple and stage.GetPrimAtPath("/Scene/Floor/FloorMesh")
    xf = UsdGeom.Xformable(apple).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert xf.ExtractTranslation() == Gf.Vec3d(0.1, 0.0, 0.02)
    # OmniGibson stores x, y, z, w; USD orient is w, x, y, z: a +90 degree turn about Z.
    q = apple.GetAttribute("xformOp:orient").Get()
    assert q.GetReal() == pytest.approx(0.7071068) and q.GetImaginary()[2] == pytest.approx(0.7071068)


def test_compose_ambiguous_target_fails(scene, tmp_path):
    r = subprocess.run([sys.executable, str(TOOLS / "compose.py"), "--scene-dir", str(scene),
                        "--out", str(tmp_path / "x"), "--target", "a"], capture_output=True, text=True)
    assert r.returncode != 0 and "matched" in r.stderr


def test_export_package(scene, tmp_path):
    out = tmp_path / "fruits_isaac"
    r = subprocess.run([sys.executable, str(TOOLS / "export.py"), "--scene-dir", str(scene), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "All references resolve" in r.stdout and "4 mesh(es) rebound to OmniPBR" in r.stdout
    assert not list(out.rglob("*.usd")), "binary .usd should be converted to .usda"
    for name in ("scene", "red_apple", "teal_plate"):
        stage = Usd.Stage.Open(str(out / f"{name}.usda"))
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert len(bodies) == (2 if name == "scene" else 1)
    # The visual mesh and its parent are bound to the OmniPBR material, not VRay or material_0.
    asset = Usd.Stage.Open(str(next(out.rglob("aaaaaa.usda"))))
    for path in ("/aaaaaa/link_textured_mesh/visuals", "/aaaaaa/link_textured_mesh/visuals/mesh"):
        target = asset.GetPrimAtPath(path).GetRelationship("material:binding").GetTargets()[0]
        assert target.name.endswith("_pbr")
    # Relative references: the package still opens after it's moved.
    moved = tmp_path / "moved"
    out.rename(moved)
    assert Usd.Stage.Open(str(moved / "scene.usda")).GetPrimAtPath("/Scene/teal_plate/link_textured_mesh")


def test_export_refuses_existing_out(scene, tmp_path):
    (tmp_path / "exists").mkdir()
    r = subprocess.run([sys.executable, str(TOOLS / "export.py"), "--scene-dir", str(scene),
                        "--out", str(tmp_path / "exists")], capture_output=True, text=True)
    assert r.returncode != 0 and "already exists" in r.stderr


FAKE_ISAAC = '''
import json, sys
name = sys.argv[sys.argv.index("--box-name") + 1]
assert "--support-aware" in sys.argv and "--rest-check=pose" in sys.argv
print("ASTRA_ISAAC_REPORT " + json.dumps({
    "ok": name != "teal_plate", "box_fell_m": 0.03, "box_pose_offset_m": 0.0, "box_slide_m": 0.0,
    "support_for": ["teal_plate"] if name == "red_apple" else []}))
'''


@pytest.mark.parametrize("min_rate,expected_rc", [(0.5, 0), (0.9, 2)])
def test_validate_scene_summary(scene, tmp_path, min_rate, expected_rc):
    """validate_scene.py with a stand-in for Isaac Sim: the fake receives settle_check.py's argv."""
    fake = tmp_path / "fake_isaac.py"
    fake.write_text(FAKE_ISAAC)
    out = tmp_path / f"validation_{expected_rc}"
    r = subprocess.run([sys.executable, str(TOOLS / "validate_scene.py"), "--scene-dir", str(scene),
                        "--out", str(out), "--min-pass-rate", str(min_rate),
                        "--isaac-python", f"{sys.executable} {fake}"], capture_output=True, text=True)
    assert r.returncode == expected_rc, r.stdout + r.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["objects"] == 2 and summary["passed"] == 1 and summary["pass_rate"] == 0.5
    assert summary["failed"] == ["teal_plate"] and summary["supports"] == {"red_apple": ["teal_plate"]}
    assert summary["ok"] is (expected_rc == 0)
    assert json.loads((out / "reports" / "red_apple.json").read_text())["ok"] is True
    assert "VALIDATION_SUMMARY" in r.stdout
