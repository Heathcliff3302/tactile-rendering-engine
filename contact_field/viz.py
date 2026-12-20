"""Shared drawing for layer 2: colour map, tactile depth image, contact dots in a MuJoCo scene."""

from __future__ import annotations

from tre_config import param

import mujoco
import numpy as np

# Inferno-like anchor colours (dark -> bright), linearly interpolated.
_ANCHORS = np.array(param("geometry.viz.anchors_rgb"), float) / 255.0


def colormap(x: np.ndarray) -> np.ndarray:
    """Values in [0, 1] -> RGB floats in [0, 1]."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0) * (len(_ANCHORS) - 1)
    i = np.minimum(x.astype(int), len(_ANCHORS) - 2)
    f = (x - i)[..., None]
    return _ANCHORS[i] * (1 - f) + _ANCHORS[i + 1] * f


def depth_image(depth_m: np.ndarray, valid: np.ndarray, scale_m: float, size: tuple[int, int] | None = None) -> np.ndarray:
    """The contact field as the camera sees it: (H, W) depth -> uint8 RGB, optionally resized.

    Invalid pixels are dark grey, no contact is the darkest colour, ``scale_m`` maps to the brightest.
    """
    rgb = colormap(depth_m / max(scale_m, 1e-9))
    rgb[depth_m <= 0] = tuple(param("geometry.viz.background_rgb"))
    rgb[~valid] = tuple(param("geometry.viz.invalid_rgb"))
    img = (rgb * 255).astype(np.uint8)
    if size is not None:
        h, w = size
        rows = (np.arange(h) * img.shape[0] // h)
        cols = (np.arange(w) * img.shape[1] // w)
        img = img[rows][:, cols]
    return img


def on_surface(points_world: np.ndarray, obj, lift_m: float = param("geometry.viz.lift_m")) -> np.ndarray:
    """Move contact points onto the object surface (plus a small lift), so the dots show the
    footprint on the plate instead of being hidden inside it."""
    sd = obj.signed_distance(points_world)
    return points_world - (sd - lift_m)[:, None] * obj.normal(points_world)


def add_contact_dots(scene: mujoco.MjvScene, points_world: np.ndarray, depth_m: np.ndarray, scale_m: float,
                     *, max_dots: int = param("geometry.viz.max_dots"), radius_m: float = param("geometry.viz.dot_radius_m")) -> int:
    """Draw contact pixels as small spheres coloured by depth. Returns how many were drawn."""
    n = len(points_world)
    if n == 0:
        return 0
    step = max(1, int(np.ceil(n / max_dots)))
    pts, dep = points_world[::step], depth_m[::step]
    colours = colormap(dep / max(scale_m, 1e-9))
    room = scene.maxgeom - scene.ngeom
    count = min(len(pts), room)
    for k in range(count):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius_m, 0, 0]), pts[k],
                            np.eye(3).ravel(), np.append(colours[k], 1.0).astype(np.float32))
        scene.ngeom += 1
    return count
