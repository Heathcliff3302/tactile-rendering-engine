"""Build kinematic world records from timestamped poses without resampling."""

from __future__ import annotations

from tre_config import param

import json
from pathlib import Path

import numpy as np

from .fingertip import FingertipModel
from .run import SCHEMA, WorldRecord


def bench_to_world(xyz_mm: np.ndarray, origin_mm=tuple(param("geometry.stage.origin_mm")), z_down_positive: bool = param("geometry.stage.z_down_positive")) -> np.ndarray:
    """Bench stage (mm, Z down positive) -> world (m, z up), relative to ``origin_mm``."""
    p = (np.asarray(xyz_mm, float) - np.asarray(origin_mm, float)) * 1e-3
    if z_down_positive:
        p = p * np.array([1.0, 1.0, -1.0])
    return p


def world_record_from_pose_stream(t_s: np.ndarray, pos_m: np.ndarray, quat_wxyz: np.ndarray, obj,
                                  fingertip: FingertipModel | None = None, source: str = "pose stream",
                                  vel_mps: np.ndarray | None = None) -> WorldRecord:
    """``vel_mps`` (optional): the analytic body velocity at each sample. Given, it is
    used as is; omitted, the velocity is the finite difference ``np.gradient`` as before."""
    t_s = np.asarray(t_s, float)
    pos_m = np.asarray(pos_m, float)
    quat_wxyz = np.asarray(quat_wxyz, float)
    if t_s.ndim != 1 or len(t_s) < 2 or np.any(np.diff(t_s) <= 0):
        raise ValueError("timestamps must be strictly increasing, at least 2 samples")
    if pos_m.shape != (len(t_s), 3) or quat_wxyz.shape != (len(t_s), 4):
        raise ValueError("pos (T, 3) and quat (T, 4) must match the timestamps")
    from contact_field.run import quat_to_matrix

    fingertip = fingertip or FingertipModel()
    gel, rigid, shell = (fingertip.vertices_m(r) for r in ("gel", "rigid", "inner_shell"))

    def min_phi(V, R, t):
        return float(np.min(obj.signed_distance(V @ R.T + t)))

    gap, rig, sh = (np.empty(len(t_s)) for _ in range(3))
    for i, (p, q) in enumerate(zip(pos_m, quat_wxyz)):
        R = quat_to_matrix(q)
        gap[i], rig[i], sh[i] = min_phi(gel, R, p), min_phi(rigid, R, p), min_phi(shell, R, p)
    if vel_mps is None:
        vel = np.gradient(pos_m, t_s, axis=0)
    else:
        vel = np.asarray(vel_mps, float)
        if vel.shape != pos_m.shape:
            raise ValueError(f"vel_mps has shape {vel.shape}, expected {pos_m.shape}")
        if not np.all(np.isfinite(vel)):
            raise ValueError("vel_mps contains non-finite values")
    interference = bool(np.any(rig < 0))
    metadata = {
        "schema": SCHEMA, "layer": 1, "source": source, "program": None,
        "pose_convention": "world frame (m, z up); object fixed; poses as given",
        "phases": [], "phase_note": "no program: phase = -1 on every frame",
        "scenario": {"object": obj.to_dict(), "source": source},
        "contact_angle_deg": None,
        "fingertip": fingertip.to_dict(), "fingertip_variant": fingertip.variant.ref(),
        "gap_definition": "min over the gel mesh vertices of the object signed distance; negative = overlap",
        "frames": len(t_s),
        "timestamps": "the input samples, unresampled",
        "velocity_source": "analytic (vel_mps given)" if vel_mps is not None else "np.gradient of the poses",
        "rigid_min_clearance_m": float(rig.min()), "inner_shell_min_clearance_m": float(sh.min()),
        "fixture_interference": interference, "gel_bottom_out": bool(np.any(sh < 0)),
        "valid": not interference, "warnings": [],
        "invalid_reason": "fixture passes through the object" if interference else "",
    }
    return WorldRecord(metadata, t_s, np.full(len(t_s), -1, np.int16), gap, pos_m, quat_wxyz, vel, rig, sh)


def load_world_record(directory: str | Path) -> WorldRecord:
    directory = Path(directory)
    meta = json.loads((directory / "world.json").read_text(encoding="utf-8"))
    with np.load(directory / "world.npz") as z:
        return WorldRecord(meta, z["t_s"], z["phase"], z["commanded_gap_m"], z["fingertip_pos_m"],
                           z["fingertip_quat_wxyz"], z["fingertip_vel_mps"], z["rigid_clearance_m"],
                           z["inner_shell_clearance_m"])
