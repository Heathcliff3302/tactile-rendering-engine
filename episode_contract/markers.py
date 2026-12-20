"""Uniform virtual sample points in an assumed centre crop. No physical marker identities."""

from __future__ import annotations

from tre_config import param

import hashlib
import json
from dataclasses import dataclass

import numpy as np

FULL_W, FULL_H = tuple(param("geometry.markers.full_px"))
CROP_W, CROP_H = tuple(param("geometry.markers.crop_px"))
CROP_TOP = (FULL_H - CROP_H) // 2
N_COLS, N_ROWS = tuple(param("geometry.markers.grid_cols_rows"))
N_MARKERS = N_COLS * N_ROWS
LAYOUT_RULE = {"kind": "uniform_centre_crop", "crop": [CROP_W, CROP_H], "full": [FULL_W, FULL_H],
               "crop_top_rows": CROP_TOP, "grid_cols_rows": [N_COLS, N_ROWS], "index": f"m = i * {N_COLS} + j",
               "u": f"(j + 0.5) * {CROP_W} / {N_COLS} - 0.5", "v_crop": f"(i + 0.5) * {CROP_H} / {N_ROWS} - 0.5",
               "pixel_centre": "integer coordinates are pixel centres", "status": "assumed virtual sampling grid"}


def marker_uv_crop() -> np.ndarray:
    """Marker centres in cropped pixel coordinates, ordered by row."""
    j, i = np.meshgrid(np.arange(N_COLS), np.arange(N_ROWS))
    u = (j + 0.5) * CROP_W / N_COLS - 0.5
    v = (i + 0.5) * CROP_H / N_ROWS - 0.5
    return np.stack([u.ravel(), v.ravel()], -1).astype(float)


def crop_to_full(uv_crop: np.ndarray) -> np.ndarray:
    uv = np.array(uv_crop, float, copy=True)
    uv[..., 1] += CROP_TOP
    return uv


def full_to_crop(uv_full: np.ndarray) -> np.ndarray:
    """Convert to crop coordinates and reject points outside the captured rows."""
    uv = np.array(uv_full, float, copy=True)
    uv[..., 1] -= CROP_TOP
    outside = (uv[..., 1] < -0.5) | (uv[..., 1] > CROP_H - 0.5)
    if np.any(outside):
        raise ValueError(f"{int(np.sum(outside))} point(s) lie in full-frame rows 0-{CROP_TOP - 1} or "
                         f"{CROP_TOP + CROP_H}-{FULL_H - 1}, which the capture crop does not contain")
    return uv


def marker_uv_full() -> np.ndarray:
    return crop_to_full(marker_uv_crop())


def check_layout_uv(uv_full: np.ndarray) -> None:
    """Independent check of a full-frame layout: every marker is the pixel-centre point of its own
    grid cell (no half-pixel slip) and lies inside the crop rows. Raises ValueError."""
    uv = np.asarray(uv_full, float)
    if uv.shape != (N_MARKERS, 2):
        raise ValueError(f"layout has shape {uv.shape}, expected ({N_MARKERS}, 2)")
    if np.any(uv[:, 1] < CROP_TOP - 0.5) or np.any(uv[:, 1] > CROP_TOP + CROP_H - 0.5):
        raise ValueError("a marker lies in full-frame rows outside the capture crop")
    j = (uv[:, 0] + 0.5) * N_COLS / CROP_W - 0.5
    i = (uv[:, 1] - CROP_TOP + 0.5) * N_ROWS / CROP_H - 0.5
    m = np.arange(N_MARKERS)
    if not (np.allclose(j, m % N_COLS, rtol=0, atol=1e-9) and np.allclose(i, m // N_COLS, rtol=0, atol=1e-9)):
        raise ValueError("markers are not at the pixel-centre points of their grid cells "
                         "(half-pixel convention or row offset wrong)")


@dataclass(frozen=True)
class MarkerLayout:
    uv_full: np.ndarray
    ref_surface_body_m: np.ndarray
    valid: np.ndarray

    def ref(self) -> dict:
        """Small description stored in the episode's sensor entry."""
        digest = hashlib.sha256(np.ascontiguousarray(self.uv_full).tobytes()
                                + np.ascontiguousarray(self.valid).tobytes()).hexdigest()
        return {"rule": LAYOUT_RULE, "n_markers": N_MARKERS, "n_valid": int(self.valid.sum()),
                "layout_sha256": digest}


def marker_layout(grid) -> MarkerLayout:
    from contact_field.points import uv_to_surface

    uv = marker_uv_full()
    check_layout_uv(uv)
    ref = uv_to_surface(grid, uv)
    valid = np.isfinite(ref).all(1)
    ref[~valid] = np.nan
    return MarkerLayout(uv, ref, valid)


def layout_rule_hash() -> str:
    return hashlib.sha256(json.dumps(LAYOUT_RULE, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()
