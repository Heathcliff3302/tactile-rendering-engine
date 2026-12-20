"""Synthetic probe law for pipeline tests. All scales are chosen, without bench fitting."""
from __future__ import annotations

from tre_config import param

import hashlib
import json
import numpy as np

SCHEMA = "tre-synthetic-probe/v1"
SOURCE_ID = param("geometry.finger_probe.source_id")
PROBE = param("geometry.finger_probe.probe")
CONSTANTS = param("geometry.finger_probe.constants")


def schema_spec() -> dict:
    return {"schema": SCHEMA, "source_id": SOURCE_ID, "provenance": "synthetic", "probe": PROBE,
            "constants": CONSTANTS, "validity": "pipeline_check_only"}


def compute_schema_hash(spec: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(spec or schema_spec(), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


SCHEMA_HASH = param("geometry.finger_probe.schema_hash")


def static_force_n(d_m):
    """Static finger force (N) at normal displacement ``d_m`` from the zero-force surface (0 below 0)."""
    c = CONSTANTS["static_stiffness"]
    d = np.maximum(np.asarray(d_m, float), 0.0)
    return c["a_n"] * np.expm1(d / c["d0_m"])


def static_displacement_m(f_n):
    """Inverse of ``static_force_n``."""
    c = CONSTANTS["static_stiffness"]
    return c["d0_m"] * np.log1p(np.maximum(np.asarray(f_n, float), 0.0) / c["a_n"])


def slow_relaxation(t_s):
    """Fraction of the force left after holding for ``t_s`` seconds."""
    c = CONSTANTS["slow_relaxation"]
    t = np.maximum(np.asarray(t_s, float), 0.0)
    return 1.0 - c["c1"] * (1.0 - np.exp(-t / c["t1_s"])) - c["c2"] * (1.0 - np.exp(-t / c["t2_s"]))
