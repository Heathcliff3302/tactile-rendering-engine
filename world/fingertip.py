"""Kinematic fingertip in body coordinates, x lateral, y forward, lengths in mm."""

from __future__ import annotations

from tre_config import param

import hashlib
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .variant import FingertipVariant, active_variant, check_part_name

MM = 1e-3


#: below are read-only aliases of it, kept for existing imports; code that can take a variant
#: should use ``FingertipModel.variant``.
VARIANT = active_variant()
PARTS: dict[str, tuple[str, ...]] = VARIANT.parts

#: Virtual projection in body coordinates (mm).
LENS_CENTRE_MM = VARIANT.lens_centre_mm
OPTICAL_AXIS = VARIANT.optical_axis

_STL = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl_triangles(path: Path) -> np.ndarray:
    """Binary STL -> (N, 3, 3) float64 triangles, in the file's units."""
    count = int(np.fromfile(path, dtype="<u4", count=1, offset=80)[0])
    raw = np.fromfile(path, dtype=_STL, count=count, offset=84)
    return raw["v"].astype(np.float64)


def rot_x(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z) unit quaternion of a rotation matrix."""
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def ray_mesh_hits(triangles: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Distances along a ray to every triangle it crosses (Moller-Trumbore), sorted."""
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q * direction).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.sort(t[hit]), np.where(hit)[0][np.argsort(t[hit])]


@dataclass
class FingertipModel:
    asset_dir: Path | None = None
    provenance: str | None = None
    source: str | None = None                       # default: the variant's geometry source
    variant: FingertipVariant = field(default_factory=active_variant)
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.provenance is None:
            self.provenance = self.variant.data["geometry_source"]["provenance"]
        if self.source is None:
            self.source = self.variant.geometry_source

    @property
    def parts(self) -> dict[str, tuple[str, ...]]:
        return self.variant.parts

    @property
    def lens_centre_mm(self) -> np.ndarray:
        return self.variant.lens_centre_mm

    @property
    def optical_axis(self) -> np.ndarray:
        return self.variant.optical_axis

    def mesh_path(self, part: str) -> Path:
        check_part_name(part)
        return Path(f"{part}.stl")

    def mesh_bytes(self, part: str) -> bytes:
        if self.asset_dir is not None:
            path = self.asset_dir / self.mesh_path(part)
            if path.resolve().parent != self.asset_dir.resolve():
                raise ValueError("mesh path escapes asset directory")
            data = path.read_bytes()
            if len(data) <= 84 or len(data) != 84 + 50 * int.from_bytes(data[80:84], "little"):
                raise ValueError("invalid binary mesh")
            return data
        from .dome import part_stl
        shape = self.variant.data["geometry"]
        if shape["kind"] != "dome-v1":
            raise ValueError("unsupported fingertip geometry")
        return part_stl(part, shape["radius_mm"], self.variant.gel_thickness_m / MM,
                        shape["segments"], tuple(self.optical_axis), tuple(shape["centre_mm"]))

    def mj_assets(self, roles=None) -> dict[str, bytes]:
        return {self.mesh_path(p).name: self.mesh_bytes(p)
                for role in (roles or self.parts) for p in self.parts[role]}

    def triangles_mm(self, role: str) -> np.ndarray:
        if role not in self._cache:
            self._cache[role] = np.concatenate([np.frombuffer(self.mesh_bytes(p), dtype=_STL, offset=84)["v"].astype(float) for p in self.parts[role]])
        return self._cache[role]

    def vertices_m(self, role: str) -> np.ndarray:
        """Unique vertices of a role's meshes, metres, body frame."""
        return np.unique(self.triangles_mm(role).reshape(-1, 3).round(5), axis=0) * MM

    @cached_property
    def sensing_centre(self) -> dict:
        """Where the optical axis leaves the outer gel, and the outward gel normal there."""
        tris = self.triangles_mm("gel")
        lens, axis = self.lens_centre_mm, self.optical_axis
        t, idx = ray_mesh_hits(tris, lens, axis)
        if len(t) == 0:
            raise RuntimeError("optical axis does not cross the gel mesh")
        distances = np.unique(t.round(5))  # shared edges can contribute multiple hits
        point = lens + t[-1] * axis
        centres = tris.mean(axis=1)
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        area = np.linalg.norm(normals, axis=1)
        normals = normals / (area[:, None] + 1e-15)
        far = normals[idx[-1]] if normals[idx[-1]] @ axis > 0 else -normals[idx[-1]]
        near = (np.linalg.norm(centres - point, axis=1) < param("geometry.dome.normal_neighborhood_mm")) & (normals @ far > param("geometry.dome.normal_cosine_min"))
        normal = (normals[near] * area[near, None]).sum(0)
        normal /= np.linalg.norm(normal)
        return {
            "point_m": point * MM,
            "normal": normal,
            "gel_thickness_along_axis_m": float(distances[-1] - distances[-2]) * MM if len(distances) > 1 else None,
            "normal_tilt_from_base_deg": float(np.degrees(np.arccos(normal[2]))),
        }

    @cached_property
    def reference_rotation(self) -> np.ndarray:
        """body frame -> world at contact angle 0: the sensing-centre normal points to world -z."""
        n = self.sensing_centre["normal"]
        tilt = np.arctan2(n[1], n[2])           # normal's angle from +z towards +y
        return rot_x(np.pi + tilt)

    def rotation(self, contact_angle_deg: float) -> np.ndarray:
        """body frame -> world. Positive angle moves the contact towards the tip."""
        return rot_x(np.radians(contact_angle_deg)) @ self.reference_rotation

    def to_dict(self) -> dict:
        centre = self.sensing_centre
        return {
            "provenance": self.provenance,
            "source": self.source,
            "parts": {role: list(parts) for role, parts in self.parts.items()},
            "optical_axis_body": self.optical_axis.tolist(),
            "lens_centre_body_mm": self.lens_centre_mm.tolist(),
            "sensing_centre_body_m": centre["point_m"].tolist(),
            "sensing_normal_body": centre["normal"].tolist(),
            "sensing_normal_tilt_from_base_deg": centre["normal_tilt_from_base_deg"],
            "gel_thickness_along_axis_m": centre["gel_thickness_along_axis_m"],
            "fingertip_variant": self.variant.ref(),
            "contact_angle_reference": "0 deg = plate perpendicular to the outer gel normal where the "
                                       "camera optical axis leaves the gel; positive = tip towards plate",
        }
