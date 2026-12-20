"""Contact objects as signed distance functions (SDF), world frame, metres.

``signed_distance(points)`` is negative inside the object. ``normal(points)`` is
the object's outward surface normal nearest each point. Layer 2 needs nothing
else from an object, so a sphere probe or a mesh SDF can be added later behind
the same two methods. Both plane and spherical contacts are supported.

``curvature(points) -> (k (N, 2), dir1 (N, 3))``: principal curvatures of the object
surface, positive where convex w.r.t. its outward normal. The plane is 0;
a sphere is 1/R.
"""

from __future__ import annotations

from tre_config import param

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HalfSpace:
    """The plate: everything below the plane through ``point`` with outward ``normal_vec``."""

    object_id: str = param("geometry.objects.HalfSpace.object_id")
    point: tuple[float, float, float] = tuple(param("geometry.objects.HalfSpace.point"))
    normal_vec: tuple[float, float, float] = tuple(param("geometry.objects.HalfSpace.normal_vec"))
    velocity_mps: tuple[float, float, float] = tuple(param("geometry.objects.HalfSpace.velocity_mps"))

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        n = np.asarray(self.normal_vec) / np.linalg.norm(self.normal_vec)
        return (np.asarray(points) - np.asarray(self.point)) @ n

    def normal(self, points: np.ndarray) -> np.ndarray:
        n = np.asarray(self.normal_vec) / np.linalg.norm(self.normal_vec)
        return np.broadcast_to(n, np.shape(points)).copy()

    def surface_velocity(self, points: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.velocity_mps, dtype=float), np.shape(points)).copy()

    def curvature(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.atleast_2d(points).shape[0]
        return np.zeros((n, 2)), np.full((n, 3), np.nan)

    def to_dict(self) -> dict:
        return {"type": "half_space", "object_id": self.object_id, "point": list(self.point),
                "normal": list(self.normal_vec), "velocity_mps": list(self.velocity_mps)}


@dataclass(frozen=True)
class Sphere:
    """A rigid ball: ``signed_distance = |x - c| - R``."""

    object_id: str = param("geometry.objects.Sphere.object_id")
    center: tuple[float, float, float] = tuple(param("geometry.objects.Sphere.center"))
    radius: float = param("geometry.objects.Sphere.radius")
    velocity_mps: tuple[float, float, float] = tuple(param("geometry.objects.Sphere.velocity_mps"))

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.asarray(points) - np.asarray(self.center), axis=-1) - self.radius

    def normal(self, points: np.ndarray) -> np.ndarray:
        d = np.asarray(points, float) - np.asarray(self.center)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def surface_velocity(self, points: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.velocity_mps, dtype=float), np.shape(points)).copy()

    def curvature(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.atleast_2d(points).shape[0]
        return np.full((n, 2), 1.0 / self.radius), np.full((n, 3), np.nan)   # umbilic: any direction

    def curvature_tensor(self, point: np.ndarray) -> np.ndarray:
        """3 x 3 tangent shape tensor at a surface point: (I - n n^T) / R."""
        n = self.normal(np.atleast_2d(point))[0]
        return (np.eye(3) - np.outer(n, n)) / self.radius

    @classmethod
    def from_ball(cls, ball) -> "Sphere":
        return cls(ball.ball_id, tuple(ball.centre_world_m.tolist()), ball.radius_m)

    def to_dict(self) -> dict:
        return {"type": "sphere", "object_id": self.object_id, "center": list(self.center),
                "radius": self.radius, "velocity_mps": list(self.velocity_mps)}
