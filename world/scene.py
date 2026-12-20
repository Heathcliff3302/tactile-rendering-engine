"""MJCF for the press scene.

Forces are not fed back to layer 1. The fingertip is
a mocap (kinematic) body and none of its geoms collide with anything
(contype = conaffinity = 0). MuJoCo never resolves the fingertip-plate pair, so
the gel can overlap the plate; that nominal overlap is what layer 2 will read.

Geom groups, toggled in the viewer with keys 0-5: 0 gel and plate, 1 rigid mount, 2 inner shell, 3 reference marker (hidden by default).
"""

from __future__ import annotations

from tre_config import param

import numpy as np

from .fingertip import FingertipModel
from .scenarios import PlateSpec

PHYSICS_DT_S = param("geometry.scene.physics_dt_s")
GROUPS = {"gel": 0, "rigid": 1, "inner_shell": 2, "internal": 3}
MATERIALS = {"gel": "gel", "rigid": "rigid_mount", "inner_shell": "shell", "internal": "internal"}


def _fmt(values) -> str:
    return " ".join(f"{float(v):.7g}" for v in np.ravel(values))


def _scene_value(key: str) -> str:
    return _fmt(param("geometry.scene." + key))


def build_mjcf(fingertip: FingertipModel, plate: PlateSpec) -> str:
    sx, sy, sz = plate.size_m
    meshes, geoms = [], []
    for role, parts in fingertip.parts.items():
        for part in parts:
            meshes.append(f'<mesh name="{part}" file="{fingertip.mesh_path(part).as_posix()}" '
                          f'scale="{_scene_value("mesh_scale")}" inertia="shell"/>')
            geoms.append(f'<geom name="{part}" type="mesh" mesh="{part}" material="{MATERIALS[role]}" '
                         f'group="{GROUPS[role]}" contype="0" conaffinity="0" mass="{_scene_value("mesh_mass")}"/>')
    return f"""
<mujoco model="press_{plate.plate_id}">
  <compiler angle="radian" boundmass="{_scene_value('compiler_boundmass')}" boundinertia="{_scene_value('compiler_boundinertia')}"/>
  <option timestep="{PHYSICS_DT_S}" gravity="{_scene_value('option_gravity')}"/>
  <visual>
    <global offwidth="{_scene_value('global_offwidth')}" offheight="{_scene_value('global_offheight')}"/>
    <quality shadowsize="{_scene_value('quality_shadowsize')}"/>
    <map znear="{_scene_value('map_znear')}"/>
    <headlight ambient="{_scene_value('headlight_ambient')}" diffuse="{_scene_value('headlight_diffuse')}"/>
  </visual>
  <asset>
    {''.join(meshes)}
    <texture name="floor" type="2d" builtin="checker" rgb1="{_scene_value('floor_rgb1')}" rgb2="{_scene_value('floor_rgb2')}"
             width="{_scene_value('floor_width')}" height="{_scene_value('floor_height')}"/>
    <material name="floor" texture="floor" texrepeat="{_scene_value('floor_texrepeat')}"/>
    <material name="gel" rgba="{_scene_value('gel_rgba')}" specular="{_scene_value('gel_specular')}" shininess="{_scene_value('gel_shininess')}"/>
    <material name="rigid_mount" rgba="{_scene_value('rigid_mount_rgba')}" specular="{_scene_value('rigid_mount_specular')}" shininess="{_scene_value('rigid_mount_shininess')}" reflectance="{_scene_value('rigid_mount_reflectance')}"/>
    <material name="shell" rgba="{_scene_value('shell_rgba')}"/>
    <material name="internal" rgba="{_scene_value('internal_rgba')}"/>
    <material name="plate" rgba="{_fmt(plate.rgba)}" specular="{_scene_value('plate_specular')}" shininess="{_scene_value('plate_shininess')}"/>
  </asset>
  <worldbody>
    <light pos="{_scene_value('light_pos')}" dir="{_scene_value('light_dir')}" diffuse="{_scene_value('light_diffuse')}"/>
    <geom name="floor" type="plane" pos="{_scene_value('floor_pos')}" size="{_scene_value('floor_size')}" material="floor"
          contype="0" conaffinity="0"/>
    <body name="plate" pos="{_scene_value('plate_pos')}">
      <geom name="plate_top" type="box" pos="{_fmt((*param('geometry.scene.plate_offset_xy_m'), -sz / 2))}" size="{sx / 2:.7g} {sy / 2:.7g} {sz / 2:.7g}"
            material="plate" group="0"/>
      <site name="plate_origin" pos="{_scene_value('plate_origin_pos')}" size="{_scene_value('plate_origin_size')}" rgba="{_scene_value('plate_origin_rgba')}"/>
    </body>
    <body name="fingertip" mocap="true" pos="{_scene_value('fingertip_pos')}">
      {''.join(geoms)}
      <site name="sensing_centre" pos="{_fmt(fingertip.sensing_centre['point_m'])}" size="{_scene_value('sensing_centre_size')}"
            rgba="{_scene_value('sensing_centre_rgba')}" group="0"/>
    </body>
    <camera name="oblique" pos="{_scene_value('oblique_pos')}" mode="targetbody" target="plate" fovy="{_scene_value('oblique_fovy')}"/>
    <camera name="side" pos="{_scene_value('side_pos')}" xyaxes="{_scene_value('side_xyaxes')}" fovy="{_scene_value('side_fovy')}"/>
  </worldbody>
</mujoco>
"""


def build_mjcf_ball(fingertip: FingertipModel, ball) -> str:
    """Same scene as ``build_mjcf`` with the plate replaced by a fixed sphere."""
    xml = build_mjcf(fingertip, PlateSpec())
    start = xml.index('    <body name="plate"')
    end = xml.index("    </body>", start) + len("    </body>")
    c = ball.centre_world_m
    sphere = (f'    <body name="ball" pos="{_fmt(c)}">\n'
              f'      <geom name="ball" type="sphere" size="{ball.radius_m:.7g}" rgba="{_fmt(ball.rgba)}" '
              f'contype="0" conaffinity="0" group="0"/>\n'
              f'      <site name="ball_top" pos="{_fmt((*param("geometry.scene.ball_top_xy_m"), ball.radius_m))}" size="{_scene_value("ball_top_size")}" rgba="{_scene_value("ball_top_rgba")}"/>\n'
              f'    </body>\n'
              f'    <body name="plate" pos="{_scene_value("plate_pos")}"/>')          # camera anchor only, no plate geom
    return xml[:start] + sphere + xml[end:]
