"""Estimate the first contact point and approach direction from a mesh gap."""

from __future__ import annotations

from tre_config import param

from dataclasses import dataclass

import numpy as np

from .kinematics import decompose, point_velocity
from .state import STATE_PARAMS


def gap_mesh(vertices_body: np.ndarray, R: np.ndarray, t: np.ndarray, obj) -> tuple[float, int]:
    """(min phi over the gel vertices, index of that vertex)."""
    phi = obj.signed_distance(vertices_body @ R.T + t)
    i = int(np.argmin(phi))
    return _gap(float(phi[i]), vertices_body, i, t)


def _gap(gap, vertices_body, i, t):
    # At tangency a rotation and translation can leave a sub-ulp negative gap.
    scale = max(float(np.max(np.abs(t))), float(np.max(np.abs(vertices_body[i]))))
    if abs(gap) <= 16 * np.spacing(scale):
        gap = 0.0
    return gap, i


class MeshGap:
    """Per-record acceleration for rigid translations. Keep the exhaustive fallback."""
    def __init__(self, vertices, obj):
        from .objects import HalfSpace, Sphere
        from scipy.spatial import cKDTree

        self.v, self.obj = vertices, obj
        self.plane = type(obj) is HalfSpace and tuple(obj.normal_vec) == (0, 0, 1)
        self.rotation = None
        self.tree = cKDTree(vertices) if type(obj) is Sphere else None

    def __call__(self, R, t):
        if self.plane:
            # The support point is invariant under translation. Keep the original
            # matrix product and first-minimum convention for the plate.
            if self.rotation is None or not np.array_equal(R, self.rotation):
                self.rotation = R.copy()
                z = (self.v @ R.T)[:, 2]
                self.index = int(z.argmin())
                self.height = z[self.index]
            gap = float((self.height + t[2]) - self.obj.point[2])
            return _gap(gap, self.v, self.index, t)
        if self.tree is not None:
            centre = R.T @ (np.asarray(self.obj.center) - t)
            d, idx = self.tree.query(centre, k=2)
            # At ties, resolve in world coordinates just as in the full search.
            if d[1] - d[0] > 1e-12:
                i = int(idx[0])
                gap, _ = gap_mesh(self.v[i:i+1], R, t, self.obj)
                return gap, i
        return gap_mesh(self.v, R, t, self.obj)


@dataclass
class Prediction:
    gap_m: float
    point_world_m: np.ndarray        # mesh-level predicted contact point
    point_body_m: np.ndarray
    pixel_flat: int | None           # nearest valid pixel to that point
    pixel_distance_m: float | None
    uv_full: np.ndarray | None       # full-resolution (u, v) of that pixel
    in_view: bool
    vn_mps: float
    ttc_s: float | None
    approach_dir: np.ndarray | None
    approach_angle_deg: float | None


def time_to_contact(gap_m: float, vn_mps: float, params: dict = STATE_PARAMS) -> float | None:
    if gap_m <= 0 or gap_m > params["g_near_m"] or not vn_mps < -params["vn_on_mps"]:
        return None
    return float(gap_m / -vn_mps)


def approach(v_r: np.ndarray, n: np.ndarray, params: dict = STATE_PARAMS):
    speed = float(np.linalg.norm(v_r))
    if speed < params["vn_on_mps"]:
        return None, None
    cos = float(np.clip(-(v_r @ n) / speed, -1.0, 1.0))
    return v_r / speed, float(np.degrees(np.arccos(cos)))


def predicted_contact(vertices_body, grid, R, t, v_body, omega, obj, spacing_m: float,
                      k_spacing: float = param("geometry.prediction.k_spacing"), params: dict = STATE_PARAMS, *, mesh_gap=None) -> Prediction:
    from .points import to_full_res_uv

    gap, i = gap_mesh(vertices_body, R, t, obj) if mesh_gap is None else mesh_gap(R, t)
    p_body = vertices_body[i]
    p = R @ p_body + t
    n = obj.normal(p[None])[0]
    v = point_velocity(p[None], t, v_body, omega, obj)
    vn = float(decompose(v, n[None])[0][0])
    flat = getattr(grid, "_flat_cache", None)
    if flat is None:
        flat = grid.flat()
        grid._flat_cache = flat          # grid arrays are static; cache the valid-pixel view
    idx, pts, _, _ = flat
    d = np.linalg.norm(pts - p_body, axis=1)
    j = int(np.argmin(d))
    in_view = bool(d[j] <= k_spacing * spacing_m)
    direction, angle = approach(v[0], n, params)
    return Prediction(gap, p, p_body, int(idx[j]), float(d[j]), to_full_res_uv(grid, np.array([idx[j]]))[0],
                      in_view, vn, time_to_contact(gap, vn, params), direction, angle)
