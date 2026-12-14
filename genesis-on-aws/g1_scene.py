"""Tabletop scene shared by the Genesis pick-and-lift task and the GR00T closed-loop test.

Matches the Isaac Sim closed-loop scene (isaac-sim-on-aws/closedloop/isaacsim_closedloop.py),
which reproduces the real episode-0 frame: a white table with four legs, a grey wall behind
it, and a cyan-blue box. Distances are metres in the robot frame (pelvis at the origin, x forward).
"""

import genesis as gs

TABLE_DEPTH = 0.6
TABLE_WIDTH = 1.2
TABLE_THICKNESS = 0.04
TABLE_LEG = 0.04
TABLE_NEAR_X = 0.18  # table near edge ahead of the pelvis
TABLE_TOP_Z = 0.67
TABLE_COLOR = (0.93, 0.93, 0.92)
WALL_X = 1.25
WALL_COLOR = (0.78, 0.79, 0.80)
BOX_COLOR = (0.10, 0.60, 0.82)
# Isaac Sim box, sized to the real dataset box.
GROOT_BOX_CENTER = (0.38, -0.045, 0.715)
GROOT_BOX_SIZE = (0.08, 0.14, 0.09)


def surface(rgb):
    return gs.surfaces.Default(color=(*rgb, 1.0))


def add_table_scene(scene, box_center, box_size, box_mass, box_friction,
                    table_near_x=TABLE_NEAR_X, table_top_z=TABLE_TOP_Z, wall_x=WALL_X):
    """Add the ground plane, table with legs, wall and blue box. Returns the box entity."""
    scene.add_entity(gs.morphs.Plane())
    cx = table_near_x + TABLE_DEPTH / 2.0
    scene.add_entity(
        gs.morphs.Box(size=(TABLE_DEPTH, TABLE_WIDTH, TABLE_THICKNESS),
                      pos=(cx, 0.0, table_top_z - TABLE_THICKNESS / 2.0), fixed=True),
        material=gs.materials.Rigid(friction=0.6),
        surface=surface(TABLE_COLOR),
    )
    leg_h = table_top_z - TABLE_THICKNESS
    for sx in (-1, 1):
        for sy in (-1, 1):
            scene.add_entity(
                gs.morphs.Box(size=(TABLE_LEG, TABLE_LEG, leg_h),
                              pos=(cx + sx * (TABLE_DEPTH / 2 - TABLE_LEG), sy * (TABLE_WIDTH / 2 - TABLE_LEG), leg_h / 2),
                              fixed=True),
                surface=surface(TABLE_COLOR),
            )
    if wall_x > 0:
        scene.add_entity(
            gs.morphs.Box(size=(0.05, 4.0, 3.0), pos=(wall_x, 0.0, 1.5), fixed=True, collision=False),
            surface=surface(WALL_COLOR),
        )
    dx, dy, dz = box_size
    return scene.add_entity(
        gs.morphs.Box(size=box_size, pos=box_center),
        material=gs.materials.Rigid(rho=box_mass / (dx * dy * dz), friction=box_friction),
        surface=surface(BOX_COLOR),
    )
