"""Compute patch centroids, contact points, tangent bases and pixel coordinates."""

from __future__ import annotations

from tre_config import param

from dataclasses import dataclass

import numpy as np

from .camera import FisheyeCamera, camera_frame_body

FULL_CAMERA = FisheyeCamera()
LATERAL_BODY = np.array([1.0, 0.0, 0.0])          # body +x
TIP_BODY = np.array([0.0, 1.0, 0.0])              # body +y, fallback


def deepest_point(x: np.ndarray, d: np.ndarray, order: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """(point, row) of the deepest contact pixel; ties go to the smallest ``order`` (flat pixel index)."""
    top = np.flatnonzero(d == d.max())
    row = int(top[np.argmin(order[top])]) if order is not None else int(top[0])
    return x[row].copy(), row


def area_centroid(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (w @ x) / w.sum()


def depth_weighted_centroid(x: np.ndarray, w: np.ndarray, d: np.ndarray) -> np.ndarray:
    wd = w * d
    return (wd @ x) / wd.sum()


def project_to_object(points: np.ndarray, obj) -> np.ndarray:
    p = np.atleast_2d(np.asarray(points, float))
    out = p - obj.signed_distance(p)[:, None] * obj.normal(p)
    return out if np.ndim(points) == 2 else out[0]


def contact_point(x: np.ndarray, w: np.ndarray, d: np.ndarray, obj) -> np.ndarray:
    """p_c: depth-weighted centroid projected onto the object surface."""
    return project_to_object(depth_weighted_centroid(x, w, d), obj)


def tangent_basis(n: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(n, float) / np.linalg.norm(n)
    for axis in (LATERAL_BODY, TIP_BODY):
        a = R @ axis
        t1 = a - (a @ n) * n
        if np.linalg.norm(t1) >= param("geometry.points.tangent_min_norm"):
            t1 /= np.linalg.norm(t1)
            return t1, np.cross(n, t1)
    raise ValueError("no usable tangent direction")


@dataclass
class Ellipse:
    a_m: float                  # semi-major axis
    b_m: float                  # semi-minor axis
    angle_deg: float
    a_eq_m: float               # sqrt(footprint / pi)
    centre_m: np.ndarray        # weighted mean of the projected points (world)


def region_ellipse(x: np.ndarray, w: np.ndarray, obj, t1: np.ndarray, t2: np.ndarray,
                   projected: np.ndarray | None = None) -> Ellipse:
    """``projected``: the points already on the object surface (for contact pixels
    x + depth * object normal, since phi = -depth there), to skip a second SDF query."""
    y = project_to_object(x, obj) if projected is None else projected
    centre = area_centroid(y, w)
    q = np.column_stack([(y - centre) @ t1, (y - centre) @ t2])
    C = (q * w[:, None]).T @ q / w.sum()
    lam, vec = np.linalg.eigh(C)
    lam = np.clip(lam, 0.0, None)
    major = vec[:, 1]
    angle = float(np.degrees(np.arctan2(major[1], major[0])))
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return Ellipse(float(2 * np.sqrt(lam[1])), float(2 * np.sqrt(lam[0])), angle,
                   float(np.sqrt(w.sum() / np.pi)), centre)


def to_full_res_uv(grid, flat_idx: np.ndarray) -> np.ndarray:
    """(N, 2) full-resolution (u, v) of grid pixels given by flat index."""
    H, W = grid.shape
    b = FULL_CAMERA.width / W
    flat_idx = np.asarray(flat_idx)
    v_b, u_b = np.divmod(flat_idx, W)
    return np.stack([(u_b + 0.5) * b - 0.5, (v_b + 0.5) * b - 0.5], -1).astype(float)


def body_to_uv(p_body_m: np.ndarray, camera: FisheyeCamera = FULL_CAMERA, *, frame=None) -> np.ndarray:
    """Full-resolution (u, v) of body-frame points (straight rays from the lens centre)."""
    origin, basis = camera_frame_body() if frame is None else frame
    d = (np.atleast_2d(p_body_m) * 1e3 - origin) @ basis
    uv = camera.project(d)
    return uv if np.ndim(p_body_m) == 2 else uv[0]


def world_to_body(p_world: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (np.asarray(p_world) - t) @ R


def surface_to_uv(p_body_m: np.ndarray) -> np.ndarray:
    """Body-frame gel surface points -> full-resolution (u, v) (same as body_to_uv)."""
    return body_to_uv(p_body_m)


def uv_to_surface(grid, uv_full: np.ndarray) -> np.ndarray:
    """Full-resolution (u, v) -> body-frame gel surface point, bilinear between the four
    grid pixels around it; NaN where any of the four is invalid or outside the grid."""
    uv = np.atleast_2d(np.asarray(uv_full, float))
    H, W = grid.shape
    b = FULL_CAMERA.width / W
    ub, vb = (uv[:, 0] + 0.5) / b - 0.5, (uv[:, 1] + 0.5) / b - 0.5
    u0, v0 = np.floor(ub).astype(int), np.floor(vb).astype(int)
    fu, fv = ub - u0, vb - v0
    out = np.full((len(uv), 3), np.nan)
    ok = (u0 >= 0) & (v0 >= 0) & (u0 + 1 < W) & (v0 + 1 < H)
    i = np.flatnonzero(ok)
    a, c = u0[i], v0[i]
    valid = grid.valid[c, a] & grid.valid[c, a + 1] & grid.valid[c + 1, a] & grid.valid[c + 1, a + 1]
    i, a, c = i[valid], a[valid], c[valid]
    P = grid.points_m
    wu, wv = fu[i][:, None], fv[i][:, None]
    out[i] = ((1 - wu) * (1 - wv) * P[c, a] + wu * (1 - wv) * P[c, a + 1] + (1 - wu) * wv * P[c + 1, a]
              + wu * wv * P[c + 1, a + 1])
    return out if np.ndim(uv_full) == 2 else out[0]
