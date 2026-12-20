"""Layer 2 acceptance gates, per run.

Thresholds are fixed before evaluation. Each gate reports ``pass``, ``fail`` or ``n/a`` (with
the reason it does not apply).

Gates that need more than one run (grid resolution, the synthetic-sphere
closed form, determinism) are in ``tests/test_contact_field.py``.

For a general surface the shallow quadric fit is a diagnostic only.
The closed-form area gate uses a sphere of known radius.
"""

from __future__ import annotations

from tre_config import param

import numpy as np

from .reference import clipped_area

THRESHOLDS = param("geometry.acceptance.thresholds")
PLANE_NORMAL = np.array([0.0, 0.0, 1.0])


def _gate(status: str, **detail) -> dict:
    return {"status": status, **detail}


def evaluate(world, world_record, field) -> dict:
    gap = world_record.commanded_gap_m
    depth = -gap
    contact = field.n_contact > 0
    gates = {}


    sel = (depth > 0) & ~field.touches_view_edge
    if sel.any():
        err = np.abs(field.max_depth_m[sel] - depth[sel]).max()
        gates["max_depth_matches_command"] = _gate("pass" if err <= THRESHOLDS["max_depth_error_m"] else "fail",
                                                   max_error_mm=err * 1e3, frames=int(sel.sum()))
    else:
        gates["max_depth_matches_command"] = _gate("n/a", reason="no in-view contact frame")


    tris = world.fingertip.triangles_mm("gel") * 1e-3 @ world.R.T
    sel = np.flatnonzero((depth >= THRESHOLDS["area_vs_clip_min_depth_m"]) & ~field.touches_view_edge
                         & (world_record.inner_shell_clearance_m > 0))
    if sel.size:
        frames = sel[np.linspace(0, sel.size - 1, min(param("geometry.acceptance.clip_sample_limit"), sel.size)).astype(int)]
        rel = [abs(field.area_m2[i] - clipped_area(tris + world_record.fingertip_pos_m[i], PLANE_NORMAL))
               / clipped_area(tris + world_record.fingertip_pos_m[i], PLANE_NORMAL) for i in frames]
        worst = float(max(rel))
        gates["area_matches_mesh_clipping"] = _gate("pass" if worst <= THRESHOLDS["area_vs_clip_rel"] else "fail",
                                                    max_rel_error=worst, frames_checked=len(frames))
    else:
        gates["area_matches_mesh_clipping"] = _gate("n/a", reason="contact always reaches the view edge "
                                                                  "or the inner shell")


    first_gap, first_field = np.argmax(gap < 0) if (gap < 0).any() else None, \
        np.argmax(contact) if contact.any() else None
    if first_gap is None:
        gates["onset_matches_layer1"] = _gate("pass" if first_field is None else "fail", note="no overlap commanded")
    else:
        delta = None if first_field is None else int(first_field - first_gap)
        ok = delta is not None and abs(delta) <= THRESHOLDS["onset_frames"]
        gates["onset_matches_layer1"] = _gate("pass" if ok else "fail", delta_frames=delta)


    false_pos = int(field.n_contact[gap > 0].sum())
    gates["no_contact_above_plate"] = _gate("pass" if false_pos == 0 else "fail", contact_pixels=false_pos)


    if field.normal_world.size:
        cos = np.clip(field.normal_world @ PLANE_NORMAL, -1, 1)
        err = float(np.degrees(np.arccos(cos.min())))
        gates["normal_matches_plate"] = _gate("pass" if err <= THRESHOLDS["normal_error_deg"] else "fail",
                                              max_error_deg=err)
    else:
        gates["normal_matches_plate"] = _gate("n/a", reason="no contact")


    if field.slip_mps.size:
        slip = float(np.linalg.norm(field.slip_mps, axis=1).max())
        gates["no_slip_in_normal_press"] = _gate("pass" if slip <= THRESHOLDS["slip_press_max_mps"] else "fail",
                                                 max_slip_mps=slip)
    else:
        gates["no_slip_in_normal_press"] = _gate("n/a", reason="no contact")


    episodes = field.metadata["episodes"]
    ids = set(np.unique(field.patch_id).tolist())
    released = not contact[-1] if contact.any() else True
    if contact.any():
        ok = len(episodes) == 1 and ids == {episodes[0]["patch_id"]} and released
        gates["single_patch_single_episode"] = _gate("pass" if ok else "fail", episodes=len(episodes),
                                                     patch_ids=sorted(ids), released=released)
    else:
        gates["single_patch_single_episode"] = _gate("n/a", reason="no contact")


    ms = float(np.percentile(field.compute_ms, param("geometry.acceptance.percentile")))
    applies = field.grid.shape == tuple(param("geometry.grid.budget_shape"))
    gates["compute_within_budget"] = _gate(
        ("pass" if ms <= THRESHOLDS["compute_ms_per_frame"] else "fail") if applies else "n/a",
        p95_ms=ms, grid=list(field.grid.shape))

    applicable = [g for g in gates.values() if g["status"] != "n/a"]
    return {"thresholds": THRESHOLDS, "gates": gates, "applicable": len(applicable),
            "passed": sum(g["status"] == "pass" for g in applicable),
            "all_passed": all(g["status"] == "pass" for g in applicable)}
