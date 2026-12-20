"""Independent synthetic test geometry. All lengths in this module are millimetres.

The gel is a hollow hemisphere facing camera +z. The camera is at its centre.
A backing, support bracket and optical reference complete the four scene roles.
No mesh files, fitted surfaces or measured intrinsics are used.
"""
from __future__ import annotations

from tre_config import param

from functools import lru_cache

import numpy as np


def _box(lo, hi):
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    points = lo + corners * (np.array(hi) - lo)
    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                      [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    return points[faces[:, [[0, 1, 2], [0, 2, 3]]]].reshape(-1, 3, 3)


def _hemi(n):
    a, b = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(-np.pi/2, np.pi/2, n + 1),
                       indexing="ij")
    p = np.stack((np.cos(a), np.sin(a)*np.sin(b), np.sin(a)*np.cos(b)), axis=-1)
    # Snap poles and the cut plane to zero to weld the two halves of each rim.
    p[np.abs(p) < 1e-12] = 0
    a, b, c, d = p[:-1,:-1], p[:-1,1:], p[1:,1:], p[1:,:-1]
    triangles = np.concatenate((np.stack((a,b,c), 2)[1:], np.stack((a,c,d), 2)[:-1]))
    rim = np.concatenate((p[:-1,0], p[:0:-1,-1]))
    return triangles.reshape(-1, 3, 3), rim


def _join(a, b):
    an, bn = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    return np.concatenate((np.stack((a, an, bn), 1), np.stack((a, bn, b), 1)))


@lru_cache(maxsize=8)
def part_stl(part, radius, thickness, segments, axis, centre_mm):
    """Return an in-memory binary STL usable by both MuJoCo and the geometry queries."""
    if not 0 < thickness < radius or segments < param("geometry.dome.min_segments") or segments % 2:
        raise ValueError("invalid dome dimensions")
    if part == "dome":
        tri, rim = _hemi(segments)
        inner = radius - thickness
        mesh = np.concatenate((radius*tri, inner*tri[:, ::-1], _join(radius*rim, inner*rim)))
    elif part == "backing":
        tri, rim = _hemi(param("geometry.dome.backing_segments"))
        mesh = (radius-thickness)*np.concatenate((tri, np.stack(
            (rim, np.roll(rim, -1, axis=0), np.zeros_like(rim)), 1)))
    elif part == "mount":
        mesh = _box(*param("geometry.dome.mount_bounds_mm"))
    elif part == "reference":
        mesh = _box(*param("geometry.dome.reference_bounds_mm"))
    else:
        raise ValueError(f"unknown synthetic part {part!r}")
    z = np.array(axis, float)
    x = np.array([1., 0., 0.]) - z * z[0]
    x /= np.linalg.norm(x)
    rows = np.zeros(len(mesh), dtype=[("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("tag", "<u2")])
    rows["points"] = mesh @ np.stack((x, np.cross(z, x), z)) + centre_mm
    return b"synthetic dome v1".ljust(80) + len(rows).to_bytes(4, "little") + rows.tobytes()
