"""Layer 2: the geometric contact field on the camera-pixel surface grid.

Per frame, for every valid pixel of the surface grid:

* nominal penetration depth = how far the undeformed gel point lies inside the
  object, measured along the object's outward normal (``-signed_distance``,
  clipped at 0). This is geometry, not deformation (layer 3's job);
* contact mask = depth > 0;
* contact normal = the object's outward normal at that point;
* slip velocity = tangential velocity of the gel point relative to the object.

Aggregates: geometric contact area, both as gel surface area inside the object
and as its footprint projected onto the object surface (sums of the pixels' own
surface areas, so neither scales with grid resolution), area-weighted centroid, maximum depth,
and whether the contact reaches the edge of the camera view (then the area is a
lower bound). Contact regions are labelled as connected pixel components
(4-connectivity) and tracked across frames into patches and episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .grid import SurfaceGrid
from .kinematics import decompose, point_velocity
from .objects import HalfSpace

SCHEMA = "tre-contact-field/v2"
SCHEMA_V1 = "tre-contact-field/v1"


@dataclass
class FieldFrame:
    depth_m: np.ndarray
    mask: np.ndarray               # (H, W) bool
    normal_obj_world: np.ndarray
    vt_world_mps: np.ndarray
    labels: np.ndarray
    area_m2: float                 # gel surface area inside the object
    footprint_m2: float            # that area projected onto the object surface
    max_depth_m: float
    centroid_world_m: np.ndarray
    touches_view_edge: bool
    n_contact: int
    vn_mps: np.ndarray | None = None


class ContactFieldEngine:
    def __init__(self, grid: SurfaceGrid, obj: HalfSpace):
        self.grid, self.obj = grid, obj
        self.idx, self.p_body, self.n_body, self.area = grid.flat()
        H, W = grid.shape
        self.shape = (H, W)
        # Pixels next to an invalid pixel or the image border: contact there means the
        # region may continue outside what the camera sees.
        edge = ~ndimage.binary_erosion(grid.valid, structure=np.ones((3, 3)), border_value=0)
        self.edge_flat = edge.ravel()[self.idx]

    def compute(self, R: np.ndarray, t: np.ndarray, v_body: np.ndarray | None = None,
                omega: np.ndarray | None = None) -> FieldFrame:
        x = self.p_body @ R.T + t
        depth = np.maximum(0.0, -self.obj.signed_distance(x))
        hit = depth > 0.0
        H, W = self.shape
        depth_img = np.zeros(H * W)
        depth_img[self.idx] = depth
        mask = depth_img.reshape(H, W) > 0.0
        labels, _ = ndimage.label(mask)
        xs, ws = x[hit], self.area[hit]
        normals = self.obj.normal(xs)
        gel_normals = self.n_body[hit] @ R.T
        footprint = float((ws * np.abs(np.einsum("ij,ij->i", gel_normals, normals))).sum())
        if v_body is None:
            slip, vn = np.zeros_like(xs), np.zeros(len(xs))
        else:
            vn, slip = decompose(point_velocity(xs, t, v_body, omega, self.obj), normals)
        area = float(ws.sum())
        centroid = (xs * ws[:, None]).sum(0) / area if area > 0 else np.full(3, np.nan)
        # contact pixels come out in flat-index order, which matches mask's row-major order
        return FieldFrame(depth_img.reshape(H, W), mask, normals, slip, labels, area, footprint,
                          float(depth.max()) if hit.any() else 0.0, centroid,
                          bool(np.any(self.edge_flat[hit])), int(hit.sum()), vn)


@dataclass
class Patch:
    patch_id: int
    first_frame: int
    last_frame: int
    peak_area_m2: float = 0.0
    peak_depth_m: float = 0.0


@dataclass
class PatchTracker:
    """Give each connected contact region a stable ID across frames (largest overlap wins)."""

    next_id: int = 1
    previous: np.ndarray | None = None          # (H, W) patch-id image of the last frame
    open: dict = field(default_factory=dict)    # patch_id -> Patch
    episodes: list = field(default_factory=list)

    def update(self, frame_index: int, frame: FieldFrame, pixel_area: np.ndarray) -> np.ndarray:
        ids = np.zeros_like(frame.labels)
        taken = set()
        for comp in range(1, frame.labels.max() + 1):
            region = frame.labels == comp
            pid = 0
            if self.previous is not None:
                overlap = self.previous[region]
                overlap = overlap[overlap > 0]
                if overlap.size:
                    values, counts = np.unique(overlap, return_counts=True)
                    for value in values[np.argsort(-counts)]:
                        if int(value) not in taken:
                            pid = int(value)
                            break
            if pid == 0:
                pid, self.next_id = self.next_id, self.next_id + 1
                self.open[pid] = Patch(pid, frame_index, frame_index)
            taken.add(pid)
            ids[region] = pid
            patch = self.open[pid]
            patch.last_frame = frame_index
            patch.peak_area_m2 = max(patch.peak_area_m2, float(pixel_area[region].sum()))
            patch.peak_depth_m = max(patch.peak_depth_m, float(frame.depth_m[region].max()))
        for pid in [p for p in self.open if p not in taken]:
            self.episodes.append(self.open.pop(pid))
        self.previous = ids
        return ids

    def finish(self) -> list[Patch]:
        self.episodes.extend(self.open.values())
        self.open = {}
        return sorted(self.episodes, key=lambda p: p.patch_id)
