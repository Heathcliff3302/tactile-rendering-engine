"""Surface grid: where each camera pixel looks on the outer gel surface.

For every pixel the ray from the lens centre is cast through the gel; the last
gel surface it leaves is the outer (contact) surface. Rays are cast with
MuJoCo's ``mj_ray`` against the gel mesh triangles. Each pixel stores the outer
surface point at its centre, and the four points at its corners, from which the
pixel's surface area and outward normal are taken. A pixel is valid only if its
centre and all four corners land on the outer gel and nothing rigid (the
rigid mount) blocks the ray first.

All quantities are in the fingertip body frame, metres. The grid
depends only on the camera and the geometry, so it is built once and cached.
"""

from __future__ import annotations

from tre_config import param

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from world.fingertip import MM, FingertipModel

from .camera import FisheyeCamera, camera_frame_body

CACHE_DIR = Path(__file__).resolve().parents[1] / "experiments" / "contact_field" / "grid_cache"
FAR_MM = param("geometry.grid.far_mm")


def _ray_model(fingertip: FingertipModel) -> tuple[mujoco.MjModel, set[int], set[int]]:
    geoms, gel, rigid = [], set(), set()
    assets = []
    for role in ("gel", "rigid"):
        for part in fingertip.parts[role]:
            assets.append(f'<mesh name="{part}" file="{fingertip.mesh_path(part).as_posix()}"/>')
            geoms.append(f'<geom name="{part}" type="mesh" mesh="{part}"/>')
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{''.join(assets)}</asset><worldbody>{''.join(geoms)}</worldbody></mujoco>",
        assets=fingertip.mj_assets(("gel", "rigid")))
    for role, target in (("gel", gel), ("rigid", rigid)):
        for part in fingertip.parts[role]:
            target.add(model.geom(part).id)
    return model, gel, rigid


def _cast_one(model, data, gel, rigid, origin_mm, d, geomid) -> float:
    first = mujoco.mj_ray(model, data, origin_mm, d, None, 1, -1, geomid)
    if first < 0:
        return np.nan
    if int(geomid[0]) in rigid:
        return -1.0                                          # housing in front of the gel: blocked
    back = mujoco.mj_ray(model, data, origin_mm + FAR_MM * d, -d, None, 1, -1, geomid)
    outer = FAR_MM - back
    # The outer surface cannot be nearer than the first surface the ray meets. If it
    # is, the inward ray slipped through an edge and hit the far side: a miss.
    if back < 0 or int(geomid[0]) not in gel or outer < first - 1e-9:
        return np.nan
    return outer


def _cast(model, data, gel, rigid, origin_mm, directions) -> np.ndarray:
    """Cast rays to the outer gel surface, retrying misses with configured direction offsets."""
    out = np.full(len(directions), np.nan)
    geomid = np.zeros(1, np.int32)
    jitter = np.array(param("geometry.grid.jitter"))
    for i, d in enumerate(directions):
        t = _cast_one(model, data, gel, rigid, origin_mm, d, geomid)
        for delta in jitter:
            if not np.isnan(t):
                break
            tilted = (d + delta) / np.linalg.norm(d + delta)
            t = _cast_one(model, data, gel, rigid, origin_mm, tilted, geomid)
        out[i] = t if t >= 0 else np.nan
    return out


@dataclass
class SurfaceGrid:
    camera: FisheyeCamera
    points_m: np.ndarray
    normals: np.ndarray
    areas_m2: np.ndarray        # (H, W) surface area seen by each pixel
    valid: np.ndarray           # (H, W) bool
    meta: dict

    @property
    def shape(self) -> tuple[int, int]:
        return self.valid.shape

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    def flat(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Valid pixels only: (flat pixel index, points, normals, areas)."""
        idx = np.flatnonzero(self.valid)
        return (idx, self.points_m.reshape(-1, 3)[idx], self.normals.reshape(-1, 3)[idx],
                self.areas_m2.ravel()[idx])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, points_m=self.points_m, normals=self.normals, areas_m2=self.areas_m2,
                            valid=self.valid, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: Path, camera: FisheyeCamera) -> "SurfaceGrid":
        with np.load(path) as z:
            return cls(camera, z["points_m"], z["normals"], z["areas_m2"], z["valid"], json.loads(str(z["meta"])))


def _cache_key(camera: FisheyeCamera, fingertip: FingertipModel) -> str:
    """Camera, fingertip variant content hash and ray settings and the mesh bytes."""
    digest = hashlib.sha256(json.dumps(camera.to_dict(), sort_keys=True).encode())
    digest.update(json.dumps(param("geometry.grid"), sort_keys=True).encode())
    digest.update(f"fingertip_variant|{fingertip.variant.variant_id}|{fingertip.variant.content_hash}".encode())
    for part in (*fingertip.parts["gel"], *fingertip.parts["rigid"]):
        digest.update(fingertip.mesh_bytes(part))
    return digest.hexdigest()[:16]


def build_grid(camera: FisheyeCamera, fingertip: FingertipModel | None = None, *, use_cache: bool = True) -> SurfaceGrid:
    fingertip = fingertip or FingertipModel()
    key = _cache_key(camera, fingertip)
    cache = CACHE_DIR / f"grid_{camera.width}x{camera.height}_{key}.npz"
    if use_cache and cache.exists():
        return SurfaceGrid.load(cache, camera)

    model, gel, rigid = _ray_model(fingertip)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    origin, basis = camera_frame_body(fingertip.variant)
    H, W = camera.height, camera.width

    def surface(u, v):
        dirs = camera.rays(u, v).reshape(-1, 3) @ basis.T
        t = _cast(model, data, gel, rigid, origin, dirs)
        return (origin + dirs * t[:, None]) * MM                       # NaN where invalid

    uc, vc = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    centre = surface(uc, vc).reshape(H, W, 3)
    ue, ve = np.meshgrid(np.arange(W + 1) - 0.5, np.arange(H + 1) - 0.5)
    corner = surface(ue, ve).reshape(H + 1, W + 1, 3)
    c00, c10, c01, c11 = corner[:-1, :-1], corner[:-1, 1:], corner[1:, :-1], corner[1:, 1:]
    cross = np.cross(c11 - c00, c01 - c10)
    area = 0.5 * np.linalg.norm(cross, axis=-1)
    normal = cross / np.where(area[..., None] > 0, 2 * area[..., None], 1.0)
    out_dir = centre * 1e3 - origin                                     # lens -> point, mm
    flip = np.einsum("hwk,hwk->hw", normal, out_dir) < 0
    normal[flip] *= -1                                                  # outward = away from the lens
    finite = np.isfinite(centre).all(-1) & np.isfinite(corner[:-1, :-1]).all(-1) & np.isfinite(corner[:-1, 1:]).all(-1) \
        & np.isfinite(corner[1:, :-1]).all(-1) & np.isfinite(corner[1:, 1:]).all(-1)
    # A pixel whose corners land on different surfaces spans a silhouette edge: reject it.
    span = np.nanmax(np.stack([np.linalg.norm(c - centre, axis=-1) for c in (c00, c10, c01, c11)]), axis=0)
    median_span = np.nanmedian(span[finite]) if finite.any() else 0.0
    valid = finite & (span < param("geometry.grid.span_multiplier") * median_span)
    for array in (centre, normal):
        array[~valid] = 0.0
    area = np.where(valid, area, 0.0)
    meta = {
        "schema": "tre-surface-grid/v1",
        "camera": camera.to_dict(),
        "camera_origin_body_mm": origin.tolist(),
        "camera_basis_body": basis.tolist(),
        "gel_part": fingertip.parts["gel"][0],
        "occluders": list(fingertip.parts["rigid"]),
        "valid_pixels": int(valid.sum()),
        "visible_area_m2": float(area.sum()),
        "refraction": "ignored: straight rays from the lens centre",
        "cache_key": key,
        "fingertip_variant": fingertip.variant.ref(),
    }
    grid = SurfaceGrid(camera, centre, normal, area, valid, meta)
    if use_cache:
        grid.save(cache)
    return grid
