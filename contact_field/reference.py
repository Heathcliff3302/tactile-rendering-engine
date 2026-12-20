"""Independent references for layer 2, computed without the pixel grid.

* ``clipped_area``: exact area of the gel mesh below the plate, by clipping every
  outer-gel triangle against the plane. Same faceted mesh, different algorithm.
* ``sphere_cap``: exact areas for a sphere of radius R cut at depth d: curved cap
  2 pi R d, projected footprint pi (2 R d - d^2). Used with a synthetic sphere
  "gel" to check the grid against closed-form geometry.
* ``analytic_cap_area``: smooth-quadric approximation of the footprint at shallow
  depth, 2 pi d / sqrt(k1 k2), with curvatures fitted to the mesh around the
  lowest point. Diagnostic only: on free-form surfaces, so this holds only
  as d -> 0, where mesh tessellation error takes over.
"""

from __future__ import annotations

from tre_config import param

import numpy as np


def clipped_area(triangles_world: np.ndarray, normal: np.ndarray, offset: float = 0.0,
                 *, projected: bool = False) -> float:
    """Area of the triangles' part with (x . normal) < offset. ``triangles_world`` is (N, 3, 3).
    ``projected``: area projected onto the plane instead of the surface area."""
    s = triangles_world @ normal - offset
    below = s < 0
    count = below.sum(1)
    total = 0.0

    def area(a, b, c):
        cross = np.cross(b - a, c - a)
        return 0.5 * (np.abs(cross @ normal) if projected else np.linalg.norm(cross, axis=-1))

    full = count == 3
    total += area(*triangles_world[full].transpose(1, 0, 2)).sum()
    for k in (1, 2):
        sel = np.flatnonzero(count == k)
        if not sel.size:
            continue
        tri, h, b = triangles_world[sel], s[sel], below[sel]

        lone = np.where(k == 1, np.argmax(b, 1), np.argmin(b, 1))
        order = (lone[:, None] + np.arange(3)) % 3
        tri = np.take_along_axis(tri, order[..., None], 1)
        h = np.take_along_axis(h, order, 1)
        p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
        q1 = p0 + (p1 - p0) * (h[:, 0] / (h[:, 0] - h[:, 1]))[:, None]
        q2 = p0 + (p2 - p0) * (h[:, 0] / (h[:, 0] - h[:, 2]))[:, None]
        corner = area(p0, q1, q2)
        total += (corner if k == 1 else area(p0, p1, p2) - corner).sum()
    return float(total)


def principal_curvatures(vertices_world: np.ndarray, normal: np.ndarray, radius: float = param("geometry.reference.fit_radius_m")):
    """Fit h = a x^2 + b xy + c y^2 (+ linear) around the lowest vertex along ``normal``."""
    h = vertices_world @ normal
    p0 = vertices_world[int(np.argmin(h))]
    e1 = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(normal, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    d = vertices_world - p0
    near = np.linalg.norm(d, axis=1) < radius
    x, y, z = d[near] @ e1, d[near] @ e2, d[near] @ normal
    A = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    a, b, c, *_ = np.linalg.lstsq(A, z, rcond=None)[0]
    k = np.linalg.eigvalsh(np.array([[2 * a, b], [b, 2 * c]]))
    return float(k[0]), float(k[1]), int(near.sum())


def analytic_cap_area(k1: float, k2: float, depth: float) -> float:
    return float(2 * np.pi * depth / np.sqrt(k1 * k2))


def sphere_cap(radius: float, depth: float) -> tuple[float, float]:
    """(curved cap area, projected footprint area) of a sphere cut at ``depth``."""
    return 2 * np.pi * radius * depth, np.pi * (2 * radius * depth - depth * depth)


def two_sphere_cap(r1: float, r2: float, depth: float) -> float:
    """Surface area of the first sphere inside the second for a given overlap."""
    D = r1 + r2 - depth
    return float(2 * np.pi * r1 * depth * (2 * r2 - depth) / (2 * D))
