#!/usr/bin/env python3
"""Package a SimFoundry reconstruction as a self-contained Isaac Sim folder of text USDA files.

In the image it runs in the `usd` env (the video_to_usda bundle does this); locally it needs OpenUSD's
Python bindings, for example:

    mamba run -n usd python /opt/real2sim/tools/export.py --scene-dir output/bottle --out bottle_isaac
    uv run --no-project --python 3.12 --with usd-core python containers/real2sim/real2sim_tools/export.py \
        --scene-dir output/bottle --out bottle_isaac

It writes:

    <out>/objects/<category>/<model>/...   each object's asset folder from s13_usd/objects, with its
                                           <model>.usd converted to <model>.usda (textures and URDF kept)
    <out>/<category>.usda                  one object on its own: drag it into an Isaac Sim stage
    <out>/scene.usda                       every object at its reconstructed pose on a static floor
    <out>/scene_objects.json               object names, categories, poses

All references are relative, so the folder can be copied or zipped. Each object keeps the physics
SimFoundry gave it: a rigid body with an estimated mass on <model>/link_textured_mesh, and
convex-hull colliders.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from pxr import Sdf, Usd, UsdPhysics

HERE = os.path.dirname(os.path.abspath(__file__))
COMPOSE = os.path.join(HERE, "compose.py")


def use_omnipbr(usda: str) -> int:
    """Rebind meshes from OmniGibson's VRay MDL material to the OmniPBR material next to it.

    The assets bind their visual mesh to OmniGibsonVRayMtl (omnigibson_vray_mtl.mdl), which only
    OmniGibson ships, so Isaac Sim renders them with its red fallback. Each asset also has an
    OmniPBR material (<category>_<model>_link_textured_mesh_pbr) on the same textures.
    """
    from pxr import UsdShade

    stage = Usd.Stage.Open(usda)
    root = stage.GetDefaultPrim()
    looks = stage.GetPrimAtPath(root.GetPath().AppendChild("Looks"))
    pbr = [c for c in looks.GetChildren() if c.GetName().endswith("_pbr") and c.IsA(UsdShade.Material)] if looks else []
    if len(pbr) != 1:
        return 0
    n = 0
    for prim in Usd.PrimRange(root):
        rel = prim.GetRelationship("material:binding")
        targets = rel.GetTargets() if rel else []
        # The VRay material, or a material that isn't in the asset (some meshes bind material_0).
        if len(targets) == 1 and (targets[0].name == "OmniGibsonVRayMtl" or not stage.GetPrimAtPath(targets[0])):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(pbr[0]))
            n += 1
    if n:
        stage.GetRootLayer().Save()
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene-dir", required=True, help="SimFoundry scene output, e.g. output/bottle")
    ap.add_argument("--out", required=True, help="folder to create")
    args = ap.parse_args()

    scene_dir, out = os.path.abspath(args.scene_dir), os.path.abspath(args.out)
    src = os.path.join(scene_dir, "s13_usd", "objects")
    if not os.path.isdir(src):
        raise SystemExit(f"no s13_usd/objects in {scene_dir}: did stage 13 of the pipeline finish?")
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists; choose another --out or remove it")
    objects_dir = os.path.join(out, "objects")
    shutil.copytree(src, objects_dir)

    # Binary .usd -> text .usda. Asset paths (textures) are relative to the layer, and the new
    # file sits next to the old one, so they still resolve.
    converted, rebound = [], 0
    for root, _, files in os.walk(objects_dir):
        for f in files:
            if f.endswith(".usd") and os.path.basename(root) == "usd":
                usd = os.path.join(root, f)
                usda = usd[:-4] + ".usda"
                layer = Sdf.Layer.FindOrOpen(usd)
                if not layer or not layer.Export(usda):
                    raise SystemExit(f"could not convert {usd}")
                os.remove(usd)
                converted.append(usda)
                rebound += use_omnipbr(usda)

    # scene.usda (and scene_objects.json) with relative references to the .usda files.
    subprocess.run([sys.executable, COMPOSE, "--scene-dir", scene_dir, "--out", out,
                    "--objects-dir", objects_dir, "--usd-ext", ".usda", "--relative"],
                   check=True, stdout=subprocess.DEVNULL)
    objects = json.load(open(os.path.join(out, "scene_objects.json")))

    # One wrapper per object, at the origin, for dragging into a stage.
    for o in objects:
        rel = "./" + os.path.relpath(o["usd"], out)
        with open(os.path.join(out, f"{o['name']}.usda"), "w") as f:
            f.write("#usda 1.0\n(\n"
                    f'    defaultPrim = "{o["name"]}"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
                    f'def Xform "{o["name"]}" (\n    prepend references = @{rel}@\n)\n{{\n}}\n')
        o["usd"] = rel
    with open(os.path.join(out, "scene_objects.json"), "w") as f:
        json.dump(objects, f, indent=1)

    # Validate: every reference and texture resolves, and each object has its rigid body.
    from pxr import UsdUtils

    problems = []
    for name in ["scene"] + [o["name"] for o in objects]:
        path = os.path.join(out, f"{name}.usda")
        _, assets, unresolved = UsdUtils.ComputeAllDependencies(path)
        # OmniPBR.mdl ships with Isaac Sim; omnigibson_vray_mtl.mdl is now unbound.
        problems += [f"{name}.usda: unresolved {u}" for u in unresolved
                     if u not in ("OmniPBR.mdl", "omnigibson_vray_mtl.mdl")]
        problems += [f"{name}.usda: asset outside the folder {a}" for a in map(str, assets)
                     if not os.path.realpath(a).startswith(os.path.realpath(out))]
        stage = Usd.Stage.Open(path)
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if name != "scene" and len(bodies) != 1:
            problems.append(f"{name}.usda: expected 1 rigid body, found {len(bodies)}")
    n_assets = len(UsdUtils.ComputeAllDependencies(os.path.join(out, "scene.usda"))[1])
    report = []
    for o in objects:
        stage = Usd.Stage.Open(os.path.join(out, f"{o['name']}.usda"))
        body = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI))
        mass = body.GetAttribute("physics:mass").Get()
        cols = sum(1 for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI))
        report.append(f"  {o['name']:<20} mass={mass:.3f} kg  colliders={cols}  {o['usd']}")

    print(f"Wrote {out}")
    print(f"  scene.usda + {len(objects)} object file(s), {len(converted)} USD layer(s) converted to USDA,"
          f" {rebound} mesh(es) rebound to OmniPBR")
    print("\n".join(report))
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    print(f"All references resolve ({n_assets} texture and asset files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
