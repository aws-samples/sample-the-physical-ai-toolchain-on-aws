#!/usr/bin/env python3
"""Compose one OpenUSD scene from a SimFoundry reconstruction, for astra_scene_to_isaac.py.

SimFoundry's stage 13 writes one physics-ready USD per object
(s13_usd/objects/<category>/<model>/usd/<model>.usd) but no scene file. This script writes
<out>/scene.usda: a /Scene prim with a static "Floor" quad at z=0 (the reconstructed objects
rest on a ground plane, not a table) and one child per object, named after its category,
that references the object's USD at the settled pose from s14_og/reconstructed_og_scene.json.

It needs only the Python standard library. It prints the scene path and, with --target, the
prim name to pass to astra_scene_to_isaac.py --box-name:

    SCENE_USD=/path/scene.usda
    TARGET_PRIM=yellow_banana
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys


def usd_path(path: str) -> str:
    if "@" in path:
        raise SystemExit(f"unsupported character '@' in asset path {path!r}")
    return "@" + path + "@"


def prim_name(category: str, used: set[str]) -> str:
    name = re.sub(r"[^A-Za-z0-9_]", "_", category) or "object"
    if name[0].isdigit():
        name = "_" + name
    base, i = name, 1
    while name in used:
        i += 1
        name = f"{base}_{i}"
    used.add(name)
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene-dir", required=True, help="SimFoundry scene output, e.g. output/fruits")
    ap.add_argument("--out", required=True, help="folder to write scene.usda into")
    ap.add_argument("--target", help="substring of the target object's category, e.g. banana")
    ap.add_argument("--floor-half-size", type=float, default=2.0)
    ap.add_argument("--objects-dir", help="per-object asset folders (default <scene-dir>/s13_usd/objects)")
    ap.add_argument("--usd-ext", default=".usd", help="object file extension, e.g. .usda after conversion")
    ap.add_argument("--relative", action="store_true",
                    help="reference objects by paths relative to --out, so the folder can be moved")
    args = ap.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    objects_dir = os.path.abspath(args.objects_dir or os.path.join(scene_dir, "s13_usd", "objects"))
    out_dir = os.path.abspath(args.out)
    og = json.load(open(os.path.join(scene_dir, "s14_og", "reconstructed_og_scene.json")))
    init = og["objects_info"]["init_info"]
    registry = og["state"]["registry"]["object_registry"]

    used: set[str] = {"Floor"}
    objects = []
    for og_name, info in init.items():
        a = info.get("args", {})
        category, model = a.get("category"), a.get("model")
        if not category or not model:
            continue  # the robot and anything else that isn't a dataset object
        usd = os.path.join(objects_dir, category, model, "usd", f"{model}{args.usd_ext}")
        if not os.path.isfile(usd):
            raise SystemExit(f"missing USD for {og_name} ({category}/{model}): {usd}")
        link = registry[og_name]["root_link"]
        x, y, z = link["pos"]
        qx, qy, qz, qw = link["ori"]  # OmniGibson stores quaternions as x, y, z, w
        scale = a.get("scale") or [1.0, 1.0, 1.0]
        objects.append(dict(name=prim_name(category, used), og_name=og_name, category=category,
                            usd=usd, pos=(x, y, z), quat=(qw, qx, qy, qz), scale=tuple(scale)))
    if not objects:
        raise SystemExit("no dataset objects found in reconstructed_og_scene.json")

    def ref(path: str) -> str:
        return "./" + os.path.relpath(path, out_dir) if args.relative else path

    h = args.floor_half_size
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Scene"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Scene"',
        "{",
        '    def Xform "Floor"',
        "    {",
        '        def Mesh "FloorMesh"',
        "        {",
        "            int[] faceVertexCounts = [4]",
        "            int[] faceVertexIndices = [0, 1, 2, 3]",
        f"            point3f[] points = [({-h}, {-h}, 0), ({h}, {-h}, 0), ({h}, {h}, 0), ({-h}, {h}, 0)]",
        "            normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (",
        '                interpolation = "vertex"',
        "            )",
        "            color3f[] primvars:displayColor = [(0.8, 0.8, 0.8)]",
        "        }",
        "    }",
    ]
    for o in objects:
        x, y, z = o["pos"]
        w, qx, qy, qz = o["quat"]
        sx, sy, sz = o["scale"]
        lines += [
            "",
            f'    def Xform "{o["name"]}" (',
            f"        prepend references = {usd_path(ref(o['usd']))}",
            "    )",
            "    {",
            f"        double3 xformOp:translate = ({x!r}, {y!r}, {z!r})",
            f"        quatd xformOp:orient = ({w!r}, {qx!r}, {qy!r}, {qz!r})",
            f"        double3 xformOp:scale = ({sx!r}, {sy!r}, {sz!r})",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
            "    }",
        ]
    lines += ["}", ""]

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(os.path.abspath(args.out), "scene.usda")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(os.path.dirname(out), "scene_objects.json"), "w") as f:
        json.dump(objects, f, indent=1)

    print(f"SCENE_USD={out}")
    for o in objects:
        print(f"  {o['name']:<16} {o['og_name']:<8} pos=({o['pos'][0]:.3f}, {o['pos'][1]:.3f}, {o['pos'][2]:.3f})",
              file=sys.stderr)
    if args.target:
        hits = [o["name"] for o in objects if args.target.lower() == o["category"].lower()]
        hits = hits or [o["name"] for o in objects if args.target.lower() in o["category"].lower()]
        if len(hits) != 1:
            raise SystemExit(f"--target {args.target!r} matched {hits or 'nothing'}; "
                             f"categories: {[o['category'] for o in objects]}")
        print(f"TARGET_PRIM={hits[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
