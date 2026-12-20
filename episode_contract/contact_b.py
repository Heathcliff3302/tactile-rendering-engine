"""Encode contact quantities and availability. Missing tangential speed is distinct from zero speed."""

from __future__ import annotations

from tre_config import param

import hashlib
import json

import numpy as np

SCHEMA = "tre-contact-b/v1"
NORMAL_STATES = ("none", "approaching", "pressing", "holding", "releasing", "separated")

# name, unit, source column, encoding, no-contact rule
_COLUMN_ROWS = (
    ("footprint_m2", "m2", "footprint_m2", "float", "value"),
    ("area_gel_m2", "m2", "area_gel_m2", "float", "value"),
    ("indentation_nominal_m", "m", "indentation_nominal_m", "float", "value"),
    ("r_eq_m", "m", "r_eq_m", "float", "null_is_unavailable"),
    ("vn_mps", "m/s", "vn_mps", "float", "value"),
    ("vt_speed_mps", "m/s", "vt_speed_mps", "float", "null_is_unavailable"),
    ("contact_present", "bool", "contact_present", "bool", "value"),
    *((f"normal_state_{s}", "bool", "normal_state", f"onehot:{s}", "value") for s in NORMAL_STATES),
    ("tangential_sliding", "bool", "tangential_state", "equals:sliding", "value"),
    ("view_truncated", "bool", "view_truncated", "bool", "value"),
)
COLUMNS = tuple({"name": n, "unit": u, "source": s, "encoding": e, "no_contact": r}
                for n, u, s, e, r in _COLUMN_ROWS)
COLUMN_NAMES = tuple(c["name"] for c in COLUMNS)
N_COLUMNS = len(COLUMNS)
NO_CONTACT_RULES = {"value": "the source value is used; a null is a load-time error",
                    "null_is_unavailable": "a null source value gives 0 with available = False"}


def schema_spec() -> dict:
    return {"schema": SCHEMA, "columns": [dict(c) for c in COLUMNS], "normal_states": list(NORMAL_STATES),
            "no_contact_rules": NO_CONTACT_RULES}


def compute_schema_hash(spec: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(spec or schema_spec(), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


SCHEMA_HASH = param("geometry.contact_b.schema_hash")


def _is_null(v) -> bool:
    return v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) or v == ""


def from_frame_table(frames: dict) -> tuple[np.ndarray, np.ndarray]:
    """``frames``: column -> sequence (T,), as in ``contact_field`` tables or the CSV."""
    T = len(frames["frame"])
    b, avail = np.zeros((T, N_COLUMNS)), np.zeros((T, N_COLUMNS), bool)
    for j, col in enumerate(COLUMNS):
        src = frames[col["source"]]
        for i in range(T):
            v = src[i]
            if _is_null(v) and col["encoding"].startswith(("onehot", "equals")) and col["source"] == "tangential_state":
                b[i, j], avail[i, j] = 0.0, True                 # no tangential state out of contact = not sliding
                continue
            if _is_null(v):
                if col["no_contact"] != "null_is_unavailable":
                    raise ValueError(f"contact B: frame {i} has a null {col['source']!r} (column {col['name']})")
                continue
            enc = col["encoding"]
            if enc == "float":
                b[i, j] = float(v)
            elif enc == "bool":
                b[i, j] = 1.0 if (v is True or v == "true" or (not isinstance(v, str) and bool(v))) else 0.0
            elif enc.startswith("onehot:"):
                if v not in NORMAL_STATES:
                    raise ValueError(f"contact B: frame {i} normal_state {v!r} not in {NORMAL_STATES}")
                b[i, j] = 1.0 if v == enc.split(":", 1)[1] else 0.0
            elif enc.startswith("equals:"):
                b[i, j] = 1.0 if v == enc.split(":", 1)[1] else 0.0
            avail[i, j] = True
    return b, avail
