"""Force and marker fields aligned to the camera timestamps. Missing contact components use NaN."""

from __future__ import annotations

from tre_config import param

import hashlib
import json
from dataclasses import dataclass

import numpy as np

SCHEMA = "tre-tactile-out/v1"
MARKER_GRID = tuple(reversed(param("geometry.markers.grid_cols_rows")))
N_MARKERS = MARKER_GRID[0] * MARKER_GRID[1]
_FRAME_LABEL = "x".join(map(str, param("geometry.markers.full_px"))) + " full frame"                    # rows x columns
FIELDS = (
    {"name": "t_s", "shape": "(T,)", "unit": "s", "frame": "camera exposure time"},
    {"name": "force_body_n", "shape": "(T,3)", "unit": "N", "frame": "fingertip body",
     "meaning": "force of the object on the gel"},
    {"name": "force_contact_n", "shape": "(T,3)", "unit": "N", "frame": "contact (n, t1, t2) of the layer 2 frame table",
     "meaning": "(Fn, Ft1, Ft2); NaN without contact; gates use Fn = [:, 0]"},
    {"name": "marker_disp_px", "shape": "(T,M,2)", "unit": "px", "frame": _FRAME_LABEL,
     "meaning": "main target"},
    {"name": "marker_valid", "shape": "(T,M)", "unit": "bool", "frame": "-"},
    {"name": "marker_disp_surface_m", "shape": "(T,M,3)", "unit": "m", "frame": "fingertip body",
     "meaning": "derived displacement on the curved gel surface"},
)
CLOCK = param("geometry.tactile_out.clock")


def schema_spec() -> dict:
    return {"schema": SCHEMA, "fields": [dict(f) for f in FIELDS], "n_markers": N_MARKERS,
            "marker_grid": list(MARKER_GRID), "clock": CLOCK, "vibration": "not in v1"}


def compute_schema_hash(spec: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(spec or schema_spec(), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


SCHEMA_HASH = param("geometry.tactile_out.schema_hash")


@dataclass
class TactileOut:
    t_s: np.ndarray
    force_body_n: np.ndarray
    force_contact_n: np.ndarray
    marker_disp_px: np.ndarray
    marker_valid: np.ndarray
    marker_disp_surface_m: np.ndarray

    def __post_init__(self):
        validate(self)

    @property
    def fn(self) -> np.ndarray:
        return self.force_contact_n[:, 0]


def validate(out: TactileOut) -> None:
    T = int(np.asarray(out.t_s).shape[0])
    shapes = {"t_s": (T,), "force_body_n": (T, 3), "force_contact_n": (T, 3),
              "marker_disp_px": (T, N_MARKERS, 2), "marker_valid": (T, N_MARKERS),
              "marker_disp_surface_m": (T, N_MARKERS, 3)}
    for name, shape in shapes.items():
        a = np.asarray(getattr(out, name))
        if a.shape != shape:
            raise ValueError(f"tactile out: {name} has shape {a.shape}, expected {shape}")
    if T > 1 and np.any(np.diff(out.t_s) <= 0):
        raise ValueError("tactile out: t_s must be strictly increasing")
    if np.asarray(out.marker_valid).dtype != bool:
        raise ValueError("tactile out: marker_valid must be bool")
    if not np.all(np.isfinite(out.force_body_n)):
        raise ValueError("tactile out: force_body_n must be finite (0 without contact)")
    fc = np.asarray(out.force_contact_n)
    if np.any(np.isnan(fc).any(1) & ~np.isnan(fc).all(1)):
        raise ValueError("tactile out: force_contact_n rows are either all NaN (no contact) or all finite")
