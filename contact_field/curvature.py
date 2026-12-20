"""Layer 2 curvature.

Sign convention: curvature is positive where the surface is convex with respect to
its own outward normal (a sphere has +1/R everywhere).

Gel side: at a point with outward normal n, take a tangent basis (e1, e2), express
the neighbours within ``r_fit`` as (x, y, h) with h along n, and fit
``h = a x^2 + b xy + c y^2 + d x + e y + f`` (the same model as
``reference.principal_curvatures``). For a convex surface the neighbours fall
below the tangent plane (h < 0), so the shape operator is ``S = -[[2a, b], [b, 2c]]``;
its eigenvalues are the principal curvatures k1 <= k2 and its eigenvectors the
principal directions. Adjacent-pixel normal differences are not used: they are set
by the mesh facets, not by the surface.

* ``gel_curvature_map``: per valid pixel, window r_fit on the pixel surface points.
  Static (geometry only), cached next to the grid, keyed by the grid key and the
  parameters; ``grid.py`` and its cache are not changed.
* ``patch_curvature``: one fit whose window is every contact pixel of the patch, so
  the scale follows the contact size; the window radius is reported with it.
* ``relative_curvature``: K_rel = K_gel + K_obj in the contact tangent plane;
  R_eq = 1 / sqrt(k'_rel k''_rel) when K_rel is positive definite, else None
  ("non-Hertzian geometry", e.g. conforming contact).

Curvature depends on the fitting window. Record its radius, sample count and residual.
"""

from __future__ import annotations

from tre_config import param

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .grid import CACHE_DIR


CURVATURE_PARAMS = param("geometry.curvature.curvature_params")
#: Algorithm version, part of the cache key and stored in the cache; bump on any change to the fit.
CURVATURE_ALGO = "quadric-v2"


def _tangent_frame(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = normal / np.linalg.norm(normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - (helper @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


@dataclass
class CurvatureFit:
    k: np.ndarray
    dir1: np.ndarray
    dir2: np.ndarray
    normal: np.ndarray
    n_points: int
    residual_m: float           # rms of the quadric fit
    window_m: float             # radius of the fit window

    def tensor(self) -> np.ndarray:
        """3 x 3 tangent shape tensor sum k_i d_i d_i^T."""
        return self.k[0] * np.outer(self.dir1, self.dir1) + self.k[1] * np.outer(self.dir2, self.dir2)


def fit_shape_operator(points: np.ndarray, centre: np.ndarray, normal: np.ndarray,
                       window_m: float | None = None, *, min_points: int | None = None) -> CurvatureFit | None:
    """Quadric fit around ``centre``; ``window_m=None`` uses every point. None if too few points."""
    min_points = CURVATURE_PARAMS["min_points"] if min_points is None else min_points
    n = normal / np.linalg.norm(normal)
    e1, e2 = _tangent_frame(n)
    d = np.asarray(points, float) - centre
    if window_m is not None:
        d = d[np.linalg.norm(d, axis=1) < window_m]
    if len(d) < min_points:
        return None
    x, y, h = d @ e1, d @ e2, d @ n
    # Least squares by normal equations on coordinates scaled by the window radius, so the


    s = float(np.max(np.abs(np.concatenate([x, y])))) or 1.0
    xs, ys, hs = x / s, y / s, h / s
    A = np.column_stack([xs * xs, xs * ys, ys * ys, xs, ys, np.ones_like(xs)])
    coef = np.linalg.solve(A.T @ A, A.T @ hs)
    a, b, c = coef[:3] / s
    residual = float(np.sqrt(np.mean((A @ coef - hs) ** 2))) * s
    S = -np.array([[2 * a, b], [b, 2 * c]])
    k, v = np.linalg.eigh(S)
    dirs = v.T @ np.vstack([e1, e2])
    window = float(window_m) if window_m is not None else float(np.linalg.norm(d, axis=1).max())
    return CurvatureFit(k, dirs[0], dirs[1], n, len(d), residual, window)


def _map_cache_path(grid, r_fit: float, min_points: int):
    key = json.dumps({"grid": grid.meta.get("cache_key"), "shape": list(grid.shape), "r_fit_m": r_fit,
                      "min_points": min_points, "algo": CURVATURE_ALGO}, sort_keys=True)
    return CACHE_DIR / f"curv_{grid.shape[1]}x{grid.shape[0]}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"


def gel_curvature_map(grid, r_fit: float | None = None, *, min_points: int | None = None,
                      use_cache: bool = True) -> dict:
    """Per-pixel gel curvature (static). Arrays: kappa (H, W, 2), dir1_body (H, W, 3),
    n_points (H, W), residual_m (H, W); NaN / 0 where the fit is unavailable."""
    r_fit = CURVATURE_PARAMS["r_fit_m"] if r_fit is None else r_fit
    min_points = CURVATURE_PARAMS["min_points"] if min_points is None else min_points
    path = _map_cache_path(grid, r_fit, min_points)
    if use_cache and grid.meta.get("cache_key") and path.exists():
        with np.load(path) as z:
            cached = {k: z[k] for k in z.files}
        if str(cached.get("algo", "")) != CURVATURE_ALGO:
            raise ValueError(f"curvature cache {path.name} was written by algorithm "
                             f"{str(cached.get('algo', '<none>'))!r}, expected {CURVATURE_ALGO!r}; delete it to rebuild")
        return cached
    H, W = grid.shape
    idx, P, N, _ = grid.flat()
    tree = cKDTree(P)
    kappa = np.full((H * W, 2), np.nan)
    dir1 = np.full((H * W, 3), np.nan)
    n_pts = np.zeros(H * W, np.int32)
    res = np.full(H * W, np.nan)
    for row, nbrs in enumerate(tree.query_ball_point(P, r_fit)):
        fit = fit_shape_operator(P[nbrs], P[row], N[row], None, min_points=min_points)
        if fit is None:
            continue
        j = idx[row]
        kappa[j], dir1[j], n_pts[j], res[j] = fit.k, fit.dir1, fit.n_points, fit.residual_m
    out = {"kappa": kappa.reshape(H, W, 2), "dir1_body": dir1.reshape(H, W, 3), "n_points": n_pts.reshape(H, W),
           "residual_m": res.reshape(H, W), "r_fit_m": np.float64(r_fit), "min_points": np.int32(min_points),
           "algo": np.str_(CURVATURE_ALGO)}
    if use_cache and grid.meta.get("cache_key"):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


def patch_curvature(points_body: np.ndarray, normals_body: np.ndarray, centre_body: np.ndarray) -> CurvatureFit | None:
    """Fit over every contact pixel of one patch (window = the patch), centred on the pixel
    nearest ``centre_body``, normal = that pixel's gel normal."""
    i = int(np.argmin(np.linalg.norm(points_body - centre_body, axis=1)))
    return fit_shape_operator(points_body, points_body[i], normals_body[i], None)


@dataclass
class RelativeCurvature:
    k_rel: np.ndarray
    r_eq_m: float | None
    hertz_A: float | None
    hertz_B: float | None


def relative_curvature(gel_tensor: np.ndarray, obj_tensor: np.ndarray, t1: np.ndarray,
                       t2: np.ndarray) -> RelativeCurvature:
    """Both tensors are 3 x 3 tangent shape tensors (convex positive w.r.t. their own normal)."""
    T = np.column_stack([t1, t2])
    M = T.T @ (gel_tensor + obj_tensor) @ T
    k = np.linalg.eigvalsh(0.5 * (M + M.T))
    if k[0] > 0:
        return RelativeCurvature(k, float(1 / np.sqrt(k[0] * k[1])), float(k[0] / 2), float(k[1] / 2))
    return RelativeCurvature(k, None, None, None)


def gel_tensor_world(cmap: dict, flat_idx: int, normal_body: np.ndarray, R: np.ndarray) -> np.ndarray | None:
    """3 x 3 world shape tensor of the gel at one pixel from the static curvature map, or None."""
    H, W = cmap["n_points"].shape
    v, u = divmod(int(flat_idx), W)
    k = cmap["kappa"][v, u]
    if not np.all(np.isfinite(k)):
        return None
    d1 = cmap["dir1_body"][v, u]
    d2 = np.cross(normal_body, d1)
    d1w, d2w = R @ d1, R @ d2
    return k[0] * np.outer(d1w, d1w) + k[1] * np.outer(d2w, d2w)
