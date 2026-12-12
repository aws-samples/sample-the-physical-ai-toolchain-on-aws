"""Settle check for physics-ready USD assets in Isaac Sim (SimFoundry's Validate step).

Run with Isaac Sim's Python (the `simfoundry` env in the SimFoundry image):

    mamba run -n simfoundry python /opt/simfoundry-tools/settle_check.py --scene scene.usda \
        --box-name yellow_banana --out out/ --headless --static-prefixes Floor --support-prefixes Floor \
        --drop-height=0.03 --rest-check=pose --support-aware

It references the scene under /World/AstraScene, makes the static prims colliders, adds the Unitree G1
pinned at --robot-xy, raises the target ("box") by --drop-height and steps physics for --settle-seconds.
With --rest-check pose the target must fall, land back within 1 cm of its starting pose and slide less
than 1 cm. With --support-aware, a target that another object rests on (support.py) is checked
without the drop. It prints one ASTRA_ISAAC_REPORT JSON line and saves scene_physics.usda and
isaac_view.png.

If the target already carries USD physics (a RigidBodyAPI on a descendant, as SimFoundry and
OmniGibson assets do), the asset's rigid body, mass and colliders are kept. Poses come from live PhysX
(omni.physx): Isaac Sim 5 keeps simulated poses in Fabric, so reading USD returns the starting pose.
Derived from isaac-sim-on-aws/astra-scene/astra_scene_to_isaac.py.
"""
from __future__ import annotations

import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--scene", required=True, help="scene.usdc exported by Blender")
parser.add_argument("--out", required=True, help="folder for scene_physics.usda and isaac_view.png")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--settle-seconds", type=float, default=3.0)
parser.add_argument("--hold-seconds", type=float, default=0.0,
                    help="keep the GUI open this long after the check (ignored when headless)")
parser.add_argument("--box-name", default="Box")
parser.add_argument("--box-mass", type=float, default=0.15)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--no-robot", action="store_true", help="skip adding the G1")
parser.add_argument("--static-prefixes", default="Floor,TableTop,TableLeg",
                    help="comma-separated top-level prim name prefixes made static colliders")
parser.add_argument("--support-prefixes", default="TableTop",
                    help="comma-separated prefixes of the static surface the box must rest on")
parser.add_argument("--robot-xy", default="0,0",
                    help="x,y of the pinned G1 base (it faces +x)")
parser.add_argument("--drop-height", type=float, default=0.0,
                    help="raise the box this far before the settle, so it must fall and land (m)")
parser.add_argument("--rest-check", choices=("bounds", "pose"), default="bounds",
                    help="bounds: the box's bottom must rest on the support (gap < 1 cm). "
                         "pose: after --drop-height, the box must land back within 1 cm of its "
                         "starting pose, which suits physics-ready assets placed by a settle")
parser.add_argument("--support-aware", action="store_true",
                    help="skip the drop for a target that another object rests on, and record what rests on it")
parser.add_argument("--camera-eye", default="1.9,-1.6,1.5")
parser.add_argument("--camera-target", default="0.4,0,0.7")
args = parser.parse_args()


def _prefixes(value):
    return tuple(p.strip() for p in value.split(",") if p.strip())


def _floats(value, n):
    vals = [float(v) for v in value.split(",")]
    if len(vals) != n:
        raise SystemExit(f"expected {n} comma-separated numbers, got {value!r}")
    return vals

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": bool(args.headless), "sync_loads": True,
                                "width": 1600, "height": 900})

import numpy as np  # noqa: E402

SCENE = "/World/AstraScene"
ROBOT = "/World/G1"
BASE_HEIGHT = 0.7923
STATIC_PREFIXES = _prefixes(args.static_prefixes)
SUPPORT_PREFIXES = _prefixes(args.support_prefixes)
ROBOT_XY = _floats(args.robot_xy, 2)
CAMERA_EYE = _floats(args.camera_eye, 3)
CAMERA_TARGET = _floats(args.camera_target, 3)
report = {"ok": False, "error": None, "scene": os.path.abspath(args.scene)}


def top_level_name(prim):
    parts = str(prim.GetPath())[len(SCENE) + 1:].split("/")
    return parts[0] if parts else ""


def world_range(prim, purposes=("default", "render")):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(purposes))
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def add_physics(stage):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterial")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(args.friction)
    api.CreateDynamicFrictionAttr(args.friction)
    api.CreateRestitutionAttr(0.0)

    box = stage.GetPrimAtPath(f"{SCENE}/{args.box_name}")
    if not box or not box.IsValid():
        raise RuntimeError(f"no prim named {args.box_name!r} under {SCENE}")
    # An asset with its own physics (SimFoundry / OmniGibson) has a RigidBodyAPI on a link
    # below the top-level prim. Keep it: a second rigid body on an ancestor is invalid.
    asset_bodies = [p for p in Usd.PrimRange(box) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    asset_physics = bool(asset_bodies)

    static = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(SCENE + "/") or not prim.IsA(UsdGeom.Mesh):
            continue
        name = top_level_name(prim)
        if name == args.box_name:
            if asset_physics:
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue  # visual mesh of a physics-ready asset
            else:
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        elif name.startswith(STATIC_PREFIXES):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
            static.append(path)
        else:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    if asset_physics:
        body = asset_bodies[0]
        mass = body.GetAttribute("physics:mass")
        report["box_mass_kg"] = round(float(mass.Get()), 4) if mass and mass.Get() else None
        report["box_physics"] = "asset"
    else:
        body = box
        UsdPhysics.RigidBodyAPI.Apply(box)
        UsdPhysics.MassAPI.Apply(box).CreateMassAttr(args.box_mass)
        report["box_mass_kg"] = args.box_mass
        report["box_physics"] = "added"
    return box, body, static


def add_robot(stage):
    from isaacsim.storage.native import get_assets_root_path
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    stage_utils.add_reference_to_stage(
        usd_path=get_assets_root_path() + "/Isaac/Robots/Unitree/G1/g1.usd", path=ROBOT)
    simulation_app.update()
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(ROBOT_XY[0], ROBOT_XY[1], BASE_HEIGHT))
    # Find the articulation root with plain USD: Articulation.fetch_articulation_root_api_prim_paths
    # isn't in every Isaac Sim release (Isaac Sim 5.1 doesn't have it).
    root = next((str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT), Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    if root is None:
        raise RuntimeError(f"no ArticulationRootAPI prim under {ROBOT}")
    joint = UsdPhysics.FixedJoint.Define(stage, f"{ROBOT}/root_joint")
    joint.CreateBody1Rel().SetTargets([Sdf.Path(root)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(ROBOT_XY[0], ROBOT_XY[1], BASE_HEIGHT))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))


def add_spectator(stage):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, "/World/Spectator")
    cam.CreateFocalLengthAttr(18.0)
    xf = UsdGeom.Xformable(cam.GetPrim())
    # Look back toward the table and robot.
    target, eye = Gf.Vec3d(*CAMERA_TARGET), Gf.Vec3d(*CAMERA_EYE)
    m = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    return str(cam.GetPath())


try:
    import isaacsim.core.experimental.utils.stage as stage_utils
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.experimental.prims import RigidPrim

    stage_utils.create_new_stage(template="sunlight")
    stage_utils.add_reference_to_stage(usd_path=os.path.abspath(args.scene), path=SCENE)
    simulation_app.update()
    stage = stage_utils.get_current_stage()

    box_prim, body_prim, static = add_physics(stage)
    report["static_colliders"] = len(static)
    report["box_prim"] = str(box_prim.GetPath())
    report["box_body"] = str(body_prim.GetPath())
    # Measure a physics-ready asset by its colliders: its visual mesh can differ from them.
    from pxr import Gf, Usd, UsdPhysics

    colliders = [p for p in Usd.PrimRange(box_prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
    if report["box_physics"] == "asset" and colliders:
        rng = Gf.Range3d()
        for p in colliders:
            # Asset colliders are usually purpose "guide", which the default bounds skip.
            rng.UnionWith(world_range(p, ("default", "render", "guide", "proxy")))
    else:
        rng = world_range(box_prim)
    box_min, box_max = rng.GetMin(), rng.GetMax()
    table_top = max((world_range(stage.GetPrimAtPath(p)).GetMax()[2] for p in static
                     if top_level_name(stage.GetPrimAtPath(p)).startswith(SUPPORT_PREFIXES)),
                    default=None)
    if table_top is None:
        raise RuntimeError(f"no static support mesh named {'/'.join(SUPPORT_PREFIXES)}* found")
    report["support"] = "/".join(SUPPORT_PREFIXES)
    report["table_top_z"] = round(float(table_top), 4)
    report["box_size_m"] = [round(float(box_max[i] - box_min[i]), 4) for i in range(3)]
    # Distance from the tracked body's origin down to the bottom of the box's bounds, so
    # the rest gap is right even when the origin isn't at the centre of the bounds.
    from pxr import Usd, UsdGeom

    body_xyz = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractTranslation()
    body_z = body_xyz[2]
    # Where the body starts once the drop is applied. Measuring the fall from here, not from
    # the first pose read after play, counts the frames that render before that read.
    bottom_offset = float(body_z - box_min[2])

    # A target that supports another object can't be drop-tested: lifting it pushes it into the
    # object above. Check it in place instead (support.py).
    drop = args.drop_height
    if args.support_aware:
        import sys as _sys

        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from support import supported_by

        def collider_bounds(top):
            cols = [p for p in Usd.PrimRange(top) if p.HasAPI(UsdPhysics.CollisionAPI)]
            r = Gf.Range3d()
            for p in cols or [top]:
                r.UnionWith(world_range(p, ("default", "render", "guide", "proxy")))
            mn, mx = r.GetMin(), r.GetMax()
            return (mn[0], mn[1], mn[2], mx[0], mx[1], mx[2])

        others = {c.GetName(): collider_bounds(c) for c in stage.GetPrimAtPath(SCENE).GetChildren()
                  if c.GetName() != args.box_name and not c.GetName().startswith(STATIC_PREFIXES)}
        target_bounds = (box_min[0], box_min[1], box_min[2], box_max[0], box_max[1], box_max[2])
        report["support_for"] = supported_by(target_bounds, others)
        if report["support_for"]:
            print(f"{args.box_name} supports {report['support_for']}: checking it in place, without the drop",
                  flush=True)
            drop = 0.0
    authored_start = np.array([body_xyz[0], body_xyz[1], body_xyz[2] + drop], dtype=float)
    if drop:
        from pxr import Gf

        xf = UsdGeom.Xformable(box_prim)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        op = ops.get("xformOp:translate")
        if op is None:
            raise RuntimeError(f"{box_prim.GetPath()} has no xformOp:translate to raise")
        t = op.Get()
        op.Set(Gf.Vec3d(t[0], t[1], t[2] + drop))
    report["drop_height_m"] = drop
    if not args.no_robot:
        add_robot(stage)
    spec = add_spectator(stage)
    simulation_app.update()

    rp = rep.create.render_product(spec, (960, 540))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])
    if not args.headless:
        try:
            from omni.kit.viewport.utility import get_active_viewport

            get_active_viewport().camera_path = spec
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: viewport setup failed: {exc}", flush=True)

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()
    body_path = str(body_prim.GetPath())
    simulation_app.update()
    # Read the live PhysX state. With Fabric (the default in Isaac Sim 5), simulated poses
    # aren't written back to USD, so a USD-backed read returns the starting pose.
    from omni.physx import get_physx_interface

    def physx_position():
        t = get_physx_interface().get_rigidbody_transformation(body_path)
        if not t.get("ret_val", False):
            raise RuntimeError(f"PhysX has no rigid body at {body_path}")
        return np.asarray(t["position"], dtype=float)[:3]

    try:
        physx_position()
        body_position, report["pose_source"] = physx_position, "omni.physx"
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: omni.physx pose read failed ({exc}); using RigidPrim", flush=True)
        box = RigidPrim(body_path)
        simulation_app.update()

        def body_position():
            return box.get_world_poses()[0].numpy().reshape(-1)[:3].astype(float)

        report["pose_source"] = "RigidPrim"
    start = body_position()

    steps = int(args.settle_seconds * 60)
    for _ in range(steps):
        simulation_app.update()
    end = body_position()

    rest_gap = float(end[2] - bottom_offset - table_top)
    slide = float(np.linalg.norm(end[:2] - authored_start[:2]))
    report.update({
        "box_start": [round(v, 4) for v in start.tolist()],
        "box_end": [round(v, 4) for v in end.tolist()],
        "box_rest_gap_m": round(rest_gap, 4),
        "box_slide_m": round(slide, 4),
        "settle_steps": steps,
    })
    fell = float(authored_start[2] - end[2])
    pose_offset = float(end[2] - body_z)  # final height relative to the pose before the drop
    report["box_fell_m"] = round(fell, 4)
    report["box_pose_offset_m"] = round(pose_offset, 4)
    report["rest_check"] = args.rest_check
    # With a drop, the box must actually have fallen: a stale pose read can't pass.
    moved = fell > 0.5 * drop if drop else True
    if not moved:
        report["error"] = f"box fell {fell:.4f} m of a {drop} m drop: physics didn't move it"
    rested = abs(pose_offset) < 0.01 if args.rest_check == "pose" else abs(rest_gap) < 0.01
    report["ok"] = moved and rested and slide < 0.01

    os.makedirs(args.out, exist_ok=True)
    img = rgb.get_data()
    if img is not None and getattr(img, "size", 0):
        from PIL import Image

        Image.fromarray(np.asarray(img)[..., :3]).save(os.path.join(args.out, "isaac_view.png"))
        report["image"] = os.path.join(args.out, "isaac_view.png")
    out_usd = os.path.join(args.out, "scene_physics.usda")
    stage.Export(out_usd)
    report["saved_stage"] = out_usd

    if not args.headless and args.hold_seconds > 0:
        # Hold by wall-clock time. Counting 60 frames per second closed the window
        # early because the GUI renders faster than 60 fps on these GPUs.
        import time

        print(f"ASTRA_ISAAC_HOLD viewing for {args.hold_seconds:.0f} s; close the window to stop sooner",
              flush=True)
        deadline = time.monotonic() + args.hold_seconds
        while time.monotonic() < deadline and simulation_app.is_running():
            simulation_app.update()
except Exception as exc:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    report["error"] = f"{type(exc).__name__}: {exc}"
finally:
    print("ASTRA_ISAAC_REPORT " + json.dumps(report), flush=True)
    simulation_app.close()
