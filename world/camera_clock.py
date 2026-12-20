"""Sample analytic positions and velocities on the configured exposure clock."""

from __future__ import annotations

from tre_config import param

import numpy as np

from .fingertip import quat_from_matrix
from .run import SCHEMA, WorldRecord
from .trajectory import PHASES, gap_at

FPS = param("geometry.camera_clock.fps")


def camera_times(t_end_s: float, fps: float = FPS) -> np.ndarray:
    """Exposure times ``k / fps`` (k = 0, 1, ...) with ``t <= t_end``; direct division, no accumulation."""
    n = int(np.floor(t_end_s * fps)) + 1
    t = np.arange(n) / fps
    return t[t <= t_end_s * (1 + 1e-12) + 1e-15]


def camera_clock_record(world, program, t_s: np.ndarray) -> WorldRecord:
    from .trajectory import program_rate

    t_s = np.asarray(t_s, float)
    gap, phase = gap_at(program, t_s)
    rate, _ = program_rate(program, t_s)
    pos = np.array([world.body_position(float(g)) for g in gap])
    quat = np.tile(quat_from_matrix(world.R), (len(t_s), 1))
    vel = rate[:, None] * np.asarray(world.normal, float)[None, :]
    if hasattr(world, "sphere_distance"):
        gap_out = np.array([world.sphere_distance(world._gel, p) for p in pos])
        rigid = np.array([world.sphere_distance(world._rigid, p) for p in pos])
        shell = np.array([world.sphere_distance(world._shell, p) for p in pos])
        obj = "ball"
    else:
        gap_out = gap
        rigid = np.array([world.clearances(p)[0] for p in pos])
        shell = np.array([world.clearances(p)[1] for p in pos])
        obj = "plate"
    interference = bool(np.any(rigid < 0.0))
    metadata = {
        "schema": SCHEMA, "layer": 1, "clock": {"fps": FPS, "time": f"k / {FPS:g}, direct division",
                                                param("geometry.camera_clock.alignment_key"): param("geometry.camera_clock.alignment_period_frames")},
        "engine": None, "force_feedback_to_layer1": False, "object": obj,
        "pose_convention": f"{obj} fixed; poses from the analytic program formula, same as the MuJoCo mocap body",
        "velocity_source": "analytic (program rate along the world normal)",
        "phases": list(PHASES), "scenario": getattr(world.scenario, "to_dict", lambda: {})(),
        "contact_angle_deg": float(world.contact_angle_deg), "fingertip": world.fingertip.to_dict(), "fingertip_variant": world.fingertip.variant.ref(),
        "gel_support_point_body_m": world.support_body.tolist(),
        "gap_definition": world.metadata_gap_definition() if hasattr(world, "metadata_gap_definition") else
        ("signed distance of the undeformed gel to the ball, min over gel vertices" if obj == "ball" else
         "signed distance from the undeformed gel support point to the plate along the plate normal"),
        "frames": len(t_s), "record_hz": FPS,
        "rigid_min_clearance_m": float(rigid.min()), "inner_shell_min_clearance_m": float(shell.min()),
        "fixture_interference": interference, "gel_bottom_out": bool(np.any(shell < 0.0)),
        "valid": not interference, "warnings": [],
        "invalid_reason": f"fixture passes through the {obj}" if interference else "",
    }
    return WorldRecord(metadata, t_s, np.asarray(phase, np.int16), gap_out, pos, quat, vel, rigid, shell)


def stroke_kinematics(world, program, t_s: np.ndarray):
    """Evaluate a ball stroke using the same trajectory as the world."""
    from .trajectory import stroke_at, stroke_rate

    t_s = np.asarray(t_s, float)
    gap, off, phase = stroke_at(program, t_s)
    g_rate, o_rate, _ = stroke_rate(program, t_s)
    pos = np.array([world.stroke_pose(float(g), float(o)) for g, o in zip(gap, off)])
    h = 1e-7
    dzdx = np.array([-(world.servo_dz(float(o) + h) - world.servo_dz(max(float(o) - h, 1e-12))) /
                     (float(o) + h - max(float(o) - h, 1e-12)) if o > h else 0.0 for o in off])
    d = world._direction
    vel = (g_rate[:, None] * np.asarray(world.normal, float)[None, :] + o_rate[:, None] * d[None, :]
           + (dzdx * o_rate)[:, None] * np.array([0.0, 0.0, 1.0])[None, :])
    return gap, off, phase, g_rate, o_rate, pos, vel


def camera_clock_stroke_record(world, program, t_s: np.ndarray) -> WorldRecord:
    """Camera-clock record of a ball stroke (``BallStrokeWorld``); see ``stroke_kinematics``."""
    from .trajectory import STROKE_PHASES

    t_s = np.asarray(t_s, float)
    _, _, phase, _, _, pos, vel = stroke_kinematics(world, program, t_s)
    quat = np.tile(quat_from_matrix(world.R), (len(t_s), 1))
    gap_out = np.array([world.sphere_distance(world._gel, p) for p in pos])
    rigid = np.array([world.sphere_distance(world._rigid, p) for p in pos])
    shell = np.array([world.sphere_distance(world._shell, p) for p in pos])
    interference = bool(np.any(rigid < 0.0))
    metadata = {
        "schema": SCHEMA, "layer": 1, "object": "ball", "program_type": "ball_stroke",
        "clock": {"fps": FPS, "time": f"k / {FPS:g}, direct division"},
        "engine": None, "force_feedback_to_layer1": False,
        "pose_convention": "ball fixed; analytic stroke poses, constant-indentation servo"
                           if world.follow_surface else "ball fixed; analytic stroke poses at fixed world z",
        "velocity_source": "analytic (program rates + servo d(dz)/dx * dx/dt)",
        "follow_surface": bool(world.follow_surface),
        "phases": list(STROKE_PHASES), "scenario": getattr(world.scenario, "to_dict", lambda: {})(),
        "contact_angle_deg": float(world.contact_angle_deg), "fingertip": world.fingertip.to_dict(), "fingertip_variant": world.fingertip.variant.ref(),
        "gel_support_point_body_m": world.support_body.tolist(),
        "stroke_direction_world": world._direction.tolist(),
        "gap_definition": "min over the gel mesh vertices of |x - c| - R (signed distance to the ball)",
        "frames": len(t_s), "record_hz": FPS,
        "rigid_min_clearance_m": float(rigid.min()), "inner_shell_min_clearance_m": float(shell.min()),
        "fixture_interference": interference, "gel_bottom_out": bool(np.any(shell < 0.0)),
        "valid": not interference, "warnings": [],
        "invalid_reason": "fixture passes through the ball" if interference else "",
    }
    return WorldRecord(metadata, t_s, np.asarray(phase, np.int16), gap_out, pos, quat, vel, rigid, shell)
