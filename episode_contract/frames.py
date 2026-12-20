"""Transform records into body coordinates and verify field content independently of timing measurements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TIMING_ARRAYS = ("compute_ms", "f_compute_ms")
TIMING_JSON_KEYS = ("p95_ms",)
RECORD_FILES = ("contact_field.npz", "world.npz", "contact_field.json", "world.json")


def _strip_timing(obj):
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k not in TIMING_JSON_KEYS}
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


def record_content_hash(directory: str | Path) -> str:
    directory = Path(directory)
    digest = hashlib.sha256()
    for name in RECORD_FILES:
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"layer 2 record {directory} lacks {name}")
        digest.update(name.encode())
        if name.endswith(".npz"):
            with np.load(path) as z:
                for key in sorted(z.files):
                    if key in TIMING_ARRAYS:
                        continue
                    a = np.ascontiguousarray(z[key])
                    digest.update(f"{key}|{a.dtype.str}|{a.shape}".encode())
                    digest.update(a.tobytes())
        else:
            data = _strip_timing(json.loads(path.read_text(encoding="utf-8")))
            digest.update(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())
    return digest.hexdigest()


def pose_body(world: dict) -> np.ndarray:
    """(T, 7) fingertip body pose in the world: position (m) then quaternion (w, x, y, z)."""
    return np.concatenate([np.asarray(world["fingertip_pos_m"], float),
                           np.asarray(world["fingertip_quat_wxyz"], float)], axis=1)


def _quat_to_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def contact_point_body(frames: dict) -> np.ndarray:
    """(T, 3) contact point p_c in the body frame, copied from the frame table; NaN without contact."""
    return np.column_stack([np.asarray(frames[f"contact_point_{a}_b"], float) for a in "xyz"])


def predicted_point_body(frames: dict, pose: np.ndarray) -> np.ndarray:
    """(T, 3) predicted contact point in the body frame (frames without contact), NaN elsewhere."""
    pw = np.column_stack([np.asarray(frames[f"predicted_point_{a}_w"], float) for a in "xyz"])
    out = np.full_like(pw, np.nan)
    for i in np.flatnonzero(np.isfinite(pw).all(1)):
        out[i] = (pw[i] - pose[i, :3]) @ _quat_to_matrix(pose[i, 3:])
    return out


def probe_pos_compat(frames: dict, pose: np.ndarray) -> np.ndarray:
    """(T, 3) v1-compatible ``probe_pos_m``: (x_b, y_b) of the contact (or predicted) point and
    the nominal indentation. Backward compatibility only."""
    p = contact_point_body(frames)
    missing = ~np.isfinite(p).all(1)
    p[missing] = predicted_point_body(frames, pose)[missing]
    if not np.isfinite(p).all():
        raise ValueError("a frame has neither a contact point nor a predicted contact point")
    return np.column_stack([p[:, 0], p[:, 1], np.asarray(frames["indentation_nominal_m"], float)])


def legacy_gel_centre(p_body: np.ndarray, fingertip=None) -> np.ndarray:
    """The v1 gel-surface frame: origin at the sensing centre, z into the gel. Tests only."""
    from world.fingertip import FingertipModel

    ft = fingertip or FingertipModel()
    c = ft.sensing_centre
    n = np.asarray(c["normal"], float)
    z = -n
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return (np.asarray(p_body, float) - c["point_m"]) @ np.column_stack([x, y, z])
