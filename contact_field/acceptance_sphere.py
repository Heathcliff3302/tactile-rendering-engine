"""Layer 2 gates for ball-probe runs.

The plate gates in ``acceptance.py`` are written for a half-space (plate normal,
mesh clipping against a plane) and are not called on ball runs. Per run here:

* G24: on contact frames that do not reach the view edge, the maximum nominal depth
  equals the layer 1 gel-to-sphere overlap, ``-commanded_gap_m``, within gate 1's
  tolerance (``THRESHOLDS["max_depth_error_m"]``, referenced, not redeclared).
* onset / no-contact-above checks reuse the plate gates' rules and thresholds.

G22 (relative curvature) and G23 (two-sphere cap area) need a synthetic sphere gel
and are in ``tests/test_l2_sphere.py``.
"""

from __future__ import annotations

import numpy as np

from .acceptance import THRESHOLDS


def _gate(status: str, **detail) -> dict:
    return {"status": status, **detail}


def g24_max_depth_matches_layer1(world_record, field) -> dict:
    overlap = -world_record.commanded_gap_m
    sel = (overlap > 0) & (field.n_contact > 0) & ~field.touches_view_edge
    if not sel.any():
        return _gate("n/a", reason="no in-view contact frame")
    err = float(np.abs(field.max_depth_m[sel] - overlap[sel]).max())
    return _gate("pass" if err <= THRESHOLDS["max_depth_error_m"] else "fail", max_error_m=err,
                 frames=int(sel.sum()), limit_m=THRESHOLDS["max_depth_error_m"])


def evaluate_sphere(world, world_record, field) -> dict:
    gap = world_record.commanded_gap_m
    contact = field.n_contact > 0
    gates = {"g24_max_depth_matches_layer1": g24_max_depth_matches_layer1(world_record, field)}
    if (gap < 0).any():
        delta = int(np.argmax(contact) - np.argmax(gap < 0)) if contact.any() else None
        ok = delta is not None and abs(delta) <= THRESHOLDS["onset_frames"]
        gates["onset_matches_layer1"] = _gate("pass" if ok else "fail", delta_frames=delta)
    false_pos = int(field.n_contact[gap > 0].sum())
    gates["no_contact_above_ball"] = _gate("pass" if false_pos == 0 else "fail", contact_pixels=false_pos)

    applicable = [g for g in gates.values() if g["status"] != "n/a"]
    return {"gates": gates, "applicable": len(applicable),
            "passed": sum(g["status"] == "pass" for g in applicable),
            "all_passed": all(g["status"] == "pass" for g in applicable)}
