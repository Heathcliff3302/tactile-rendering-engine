"""Evaluate geometry, motion, event timing and field consistency on applicable scenes."""

from __future__ import annotations

from tre_config import param

import numpy as np

from .kinematics import program_velocity

THRESHOLDS_Q = param("geometry.acceptance_quantities.thresholds_q")


G14_PHASES = ("press", "hold", "release")


def _gate(status: str, **detail) -> dict:
    return {"status": status, **detail}


def steady_frames(phase: np.ndarray) -> np.ndarray:
    """Frames whose neighbours share their phase: the pose finite difference is exact there
    (the program is piecewise linear; frames next to a phase switch are excluded)."""
    phase = np.asarray(phase)
    ok = np.zeros(phase.shape, bool)
    if phase.size >= 3:
        ok[1:-1] = (phase[:-2] == phase[1:-1]) & (phase[2:] == phase[1:-1])
    return ok


def g14_vn_matches_program(world_record, field, *, threshold: float | None = None) -> dict:
    """G14: per contact pixel, |vn - d(gap)/dt| in the press, hold and release phases."""
    from world.trajectory import PHASES

    threshold = THRESHOLDS_Q["g14_vn_vs_program_mps"] if threshold is None else threshold
    if field.vn_mps is None:
        return _gate("n/a", reason="record has no vn_mps")
    program = world_record.metadata["scenario"]["program"]
    from world.scenarios import PressProgram

    rate, phase = program_velocity(PressProgram(**program), world_record.t_s)
    if not np.array_equal(phase, world_record.phase):
        return _gate("fail", reason="program phases disagree with the layer 1 record")
    wanted = np.isin(phase, [PHASES.index(p) for p in G14_PHASES]) & steady_frames(phase)
    sel = wanted[field.frame]
    if not sel.any():
        return _gate("n/a", reason="no contact pixel in a steady press/hold/release frame")
    err = np.abs(field.vn_mps[sel].astype(np.float64) - rate[field.frame[sel]])
    worst = float(err.max())
    per_phase = {}
    for name in G14_PHASES:
        s = sel & (phase[field.frame] == PHASES.index(name))
        if s.any():
            per_phase[name] = {"vn_mean_mps": float(field.vn_mps[s].mean()),
                               "program_mps": float(rate[field.frame[s]].mean())}
    return _gate("pass" if worst <= threshold else "fail", max_error_mps=worst,
                 frames=int(np.unique(field.frame[sel]).size), pixels=int(sel.sum()), per_phase=per_phase)


def grid_spacing_m(grid) -> float:
    """Median distance between 4-neighbour valid pixels' surface points."""
    P, V = grid.points_m, grid.valid
    d = []
    for a, b, va, vb in ((P[:, 1:], P[:, :-1], V[:, 1:], V[:, :-1]), (P[1:], P[:-1], V[1:], V[:-1])):
        ok = va & vb
        d.append(np.linalg.norm(a[ok] - b[ok], axis=-1))
    return float(np.median(np.concatenate(d)))


def contact_pixels_world(world_record, field, i: int):
    """(flat idx, world points, footprint weights, depth, object normals, R, t) of frame i."""
    from .run import quat_to_matrix

    lo, hi = np.searchsorted(field.frame, [i, i + 1])
    pix = field.pixel[lo:hi]
    R = quat_to_matrix(world_record.fingertip_quat_wxyz[i])
    t = world_record.fingertip_pos_m[i]
    pts = field.grid.points_m.reshape(-1, 3)[pix]
    n_g = field.grid.normals.reshape(-1, 3)[pix] @ R.T
    n_o = field.normal_obj_world[lo:hi].astype(np.float64)
    w = field.grid.areas_m2.ravel()[pix] * np.abs(np.einsum("ij,ij->i", n_g, n_o))
    return pix, pts @ R.T + t, w, field.depth_m[lo:hi].astype(np.float64), n_o, R, t


def g16_contact_point_on_object(world_record, field, obj=None, *, project: bool = True) -> dict:
    """G16: |phi(p_c)| on every contact frame (p_c = depth-weighted centroid projected)."""
    from .objects import HalfSpace
    from .points import contact_point, depth_weighted_centroid

    obj = obj or HalfSpace()
    frames = np.unique(field.frame)
    if not frames.size:
        return _gate("n/a", reason="no contact")
    worst = 0.0
    for i in frames:
        _, x, w, d, _, _, _ = contact_pixels_world(world_record, field, int(i))
        p = contact_point(x, w, d, obj) if project else depth_weighted_centroid(x, w, d)
        worst = max(worst, float(abs(obj.signed_distance(p[None])[0])))
    return _gate("pass" if worst <= THRESHOLDS_Q["g16_on_object_m"] else "fail", max_abs_phi_m=worst,
                 frames=int(frames.size))


def g17_deepest_is_support(world, world_record, field, *, support_body=None) -> dict:
    """Check the deepest visible pixel against the mesh support point."""
    from .acceptance import THRESHOLDS
    from .points import deepest_point

    support = world.support_body if support_body is None else np.asarray(support_body)
    limit = THRESHOLDS_Q["g17_k_spacing"] * grid_spacing_m(field.grid)
    limit_depth = THRESHOLDS["max_depth_error_m"]
    frames = [int(i) for i in np.unique(field.frame) if not field.touches_view_edge[i]]
    if not frames:
        return _gate("n/a", reason="contact reaches the view edge on every contact frame")
    nearest, gap, argmax_dist = [], [], []
    for i in frames:
        pix, x, _, d, _, R, t = contact_pixels_world(world_record, field, i)
        s = R @ support + t
        dist = np.linalg.norm(x - s, axis=1)
        ties = np.flatnonzero(dist == dist.min())
        j = int(ties[np.argmin(pix[ties])])
        nearest.append(float(dist[j]))
        gap.append(float(d.max() - d[j]))
        argmax_dist.append(float(np.linalg.norm(deepest_point(x, d, pix)[0] - s)))
    ok = max(nearest) <= limit and max(gap) <= limit_depth
    return _gate("pass" if ok else "fail", max_nearest_m=max(nearest), max_depth_gap_m=max(gap),
                 limit_m=limit, limit_depth_m=limit_depth,
                 argmax_distance_m={"max": max(argmax_dist), "median": float(np.median(argmax_dist))},
                 frames=len(frames))


def local_spacing_m(grid, flat_idx: int) -> float:
    """Median distance from a pixel's surface point to its valid 4-neighbours (grid rows/cols)."""
    H, W = grid.shape
    v, u = divmod(int(flat_idx), W)
    p = grid.points_m[v, u]
    d = [np.linalg.norm(grid.points_m[vv, uu] - p) for vv, uu in ((v - 1, u), (v + 1, u), (v, u - 1), (v, u + 1))
         if 0 <= vv < H and 0 <= uu < W and grid.valid[vv, uu]]
    return float(np.median(d))


def g25_gap_mesh_matches_layer1(world, world_record, obj=None, *, R_override=None) -> dict:
    """G25: on every frame, |gap_mesh - layer 1 commanded_gap| (both over the gel vertices)."""
    from .objects import HalfSpace
    from .prediction import gap_mesh
    from .run import quat_to_matrix

    obj = obj or HalfSpace()
    V = world.fingertip.vertices_m("gel")
    gm = np.array([gap_mesh(V, quat_to_matrix(q) if R_override is None else R_override, p, obj)[0]
                   for q, p in zip(world_record.fingertip_quat_wxyz, world_record.fingertip_pos_m)])
    err = float(np.abs(gm - world_record.commanded_gap_m).max())
    return _gate("pass" if err <= THRESHOLDS_Q["g25_gap_mesh_m"] else "fail", max_error_m=err,
                 frames=int(gm.size))


def _prediction(world, world_record, field, i, obj, *, vn_override=None):
    from .prediction import predicted_contact, time_to_contact
    from .run import quat_to_matrix

    R = quat_to_matrix(world_record.fingertip_quat_wxyz[i])
    pr = predicted_contact(world.fingertip.vertices_m("gel"), field.grid, R, world_record.fingertip_pos_m[i],
                           world_record.fingertip_vel_mps[i], None, obj, grid_spacing_m(field.grid),
                           THRESHOLDS_Q["g17_k_spacing"])
    if vn_override is not None:
        pr.ttc_s = time_to_contact(pr.gap_m, vn_override)
    return pr


def g26_ttc_predicts_onset(world, world_record, field, obj=None, *, vn_override=None) -> dict:
    """G26: in the last constant-velocity segment before onset (press), on every no-contact
    frame with a ttc, round((t + ttc)/dt) is within the onset tolerance of the onset frame."""
    from world.trajectory import PHASES

    from .acceptance import THRESHOLDS
    from .objects import HalfSpace

    obj = obj or HalfSpace()
    contact = field.n_contact > 0
    if not contact.any():
        return _gate("n/a", reason="no contact")
    onset = int(np.argmax(contact))
    dt = float(np.median(np.diff(world_record.t_s)))
    press = PHASES.index("press")
    errs = []
    for i in range(onset):
        if world_record.phase[i] != press:
            continue
        pr = _prediction(world, world_record, field, i, obj, vn_override=vn_override)
        if pr.ttc_s is not None:
            errs.append(int(round((world_record.t_s[i] + pr.ttc_s) / dt) - round(world_record.t_s[onset] / dt)))
    if not errs:
        return _gate("n/a", reason="no frame with a ttc in the press segment")
    worst = max(abs(e) for e in errs)
    return _gate("pass" if worst <= THRESHOLDS["onset_frames"] else "fail", max_frames=worst, frames=len(errs))


def g27_predicted_point_is_onset_point(world, world_record, field, obj=None, *, p_pred_body=None) -> dict:
    """G27' (same form as G17'): at the onset frame (in view), the contact pixel nearest the
    predicted point of the last no-contact frame lies within k x grid spacing of it and is no
    shallower than the deepest pixel by more than gate 1's depth tolerance."""
    from .acceptance import THRESHOLDS
    from .objects import HalfSpace

    obj = obj or HalfSpace()
    contact = field.n_contact > 0
    if not contact.any():
        return _gate("n/a", reason="no contact")
    onset = int(np.argmax(contact))
    if onset == 0:
        return _gate("n/a", reason="contact from the first frame: no preceding no-contact frame")
    if field.touches_view_edge[onset]:
        return _gate("n/a", reason="onset contact reaches the view edge")
    if p_pred_body is None:
        p_pred_body = _prediction(world, world_record, field, onset - 1, obj).point_body_m
    # compared in the body frame: pixel surface points vs p_pred, both body frame
    lo, hi = np.searchsorted(field.frame, [onset, onset + 1])
    pix = field.pixel[lo:hi]
    xB = field.grid.points_m.reshape(-1, 3)[pix]
    d = field.depth_m[lo:hi].astype(np.float64)
    dist = np.linalg.norm(xB - np.asarray(p_pred_body), axis=1)
    ties = np.flatnonzero(dist == dist.min())
    j = int(ties[np.argmin(pix[ties])])
    limit = THRESHOLDS_Q["g17_k_spacing"] * grid_spacing_m(field.grid)
    ok = dist[j] <= limit and d.max() - d[j] <= THRESHOLDS["max_depth_error_m"]
    deepest = int(np.flatnonzero(d == d.max())[np.argmin(pix[d == d.max()])])
    return _gate("pass" if ok else "fail", nearest_m=float(dist[j]), depth_gap_m=float(d.max() - d[j]),
                 limits={"distance_m": limit, "depth_m": THRESHOLDS["max_depth_error_m"]},
                 deepest_distance_m=float(dist[deepest]), onset_frame=onset)


def g28_stroke_vt(world_record, field, v_cmd_world: np.ndarray) -> dict:
    """G28: in steady stroke frames, every contact pixel has |vt - v_cmd| and |vn| within the configured tolerance."""
    from world.trajectory import STROKE_PHASES

    sel_frames = steady_frames(world_record.phase) & (world_record.phase == STROKE_PHASES.index("stroke"))
    sel = sel_frames[field.frame]
    if not sel.any():
        return _gate("n/a", reason="no contact pixel in a steady stroke frame")
    vt_err = float(np.linalg.norm(field.vt_world_mps[sel].astype(np.float64) - v_cmd_world, axis=1).max())
    vn = float(np.abs(field.vn_mps[sel]).max())
    lim = THRESHOLDS_Q["g28_stroke_vt_mps"]
    return _gate("pass" if vt_err <= lim and vn <= lim else "fail", max_vt_error_mps=vt_err, max_abs_vn_mps=vn,
                 frames=int(np.unique(field.frame[sel]).size), pixels=int(sel.sum()))


def reference_states(world_record, signals: dict, phases: tuple[str, ...]) -> list[str]:
    """Expected derived state from the layer 1 phase label and the commanded gap (acceptance only).

    press/approach with gap in (0, g_near] -> approaching; press with overlap -> pressing;
    hold/hold2 -> holding; stroke -> sliding; release with overlap -> releasing; after
    release within g_near and not moving towards -> separated; otherwise none.
    """
    from .state import STATE_PARAMS

    g_near = STATE_PARAMS["g_near_m"]
    out, released = [], False

    # decided the same way on both sides
    for ph_i, gap in zip(world_record.phase, signals["gap"]):
        ph = phases[int(ph_i)]
        if gap < 0:
            released = False
            out.append({"press": "pressing", "hold": "holding", "hold2": "holding", "stroke": "sliding",
                        "release": "releasing"}.get(ph, "pressing"))
            continue
        if ph in ("release", "retract", "post") and (released or (out and out[-1] in ("releasing", "separated"))):
            released = True
            out.append("separated" if gap <= g_near else "none")
            if gap > g_near:
                released = False
            continue
        out.append("approaching" if ph in ("approach", "press") and gap <= g_near else "none")
    return out


def g29_state_sequence(world_record, states: list, phases: tuple[str, ...], signals: dict, *,
                       g25: dict | None = None) -> dict:
    """G29: derived state equals the reference outside
    ``allowed = U_s [s - 1, s + min_dwell_frames)`` over every reference change frame s.
    The one frame before a change is the half-width of the layer 1 central-difference
    velocity (same source as G14's ``steady_frames``). The reference uses the mesh gap,
    so it is trusted only if G25 passed on the same run; otherwise G29 fails."""
    from .state import STATE_PARAMS

    if g25 is not None and g25.get("status") != "pass":
        return _gate("fail", reason="reference gap not trusted: G25 failed")
    ref = np.array(reference_states(world_record, signals, phases), dtype=object)
    got = np.array([s.state for s in states], dtype=object)
    T = len(ref)
    allowed = np.zeros(T, bool)
    for s in np.flatnonzero(ref[1:] != ref[:-1]) + 1:
        from .state import min_dwell_frames

        allowed[max(0, s - 1):min(T, s + min_dwell_frames(world_record.t_s))] = True
    mismatch = (got != ref) & ~allowed
    bad = [(int(i), ref[i], got[i]) for i in np.flatnonzero(mismatch)]
    seq = [got[0]] + [g for k, g in enumerate(got[1:], 1) if g != got[k - 1]]
    return _gate("pass" if not bad else "fail", mismatches=len(bad), first_mismatches=bad[:5],
                 sequence=[str(x) for x in seq])


def g31_events(states: list, signals: dict) -> dict:
    """G31: one onset and one release per press; onset frame = first negative mesh-gap frame."""
    onsets = [i for i, s in enumerate(states) if s.event_onset]
    releases = [i for i, s in enumerate(states) if s.event_release]
    impacts = [i for i, s in enumerate(states) if s.event_impact]
    first_neg = int(np.argmax(signals["contact"])) if signals["contact"].any() else None
    ok = len(onsets) == 1 and len(releases) == 1 and onsets[0] == first_neg
    return _gate("pass" if ok else "fail", onsets=onsets, releases=releases, impacts=impacts,
                 first_negative_gap_frame=first_neg)


def _states_from_table(frames: dict) -> list:
    from .state import StateOutput

    return [StateOutput(n, t, s, bool(a), bool(b), bool(c)) for n, t, s, a, b, c in
            zip(frames["normal_state"], frames["tangential_state"], frames["state"], frames["event_onset"],
                frames["event_release"], frames["event_impact"])]


def g33_compute_within_budget(frames: dict, grid) -> dict:
    """G33: layer 2 field + every quantity, per frame, p95 (gate 8's budget, referenced)."""
    from .acceptance import THRESHOLDS

    p95 = float(np.percentile(frames["compute_ms"], param("geometry.acceptance.percentile")))
    if grid.shape != tuple(param("geometry.grid.budget_shape")):
        return _gate("n/a", reason="budget applies at the configured grid resolution", p95_ms=p95)
    return _gate("pass" if p95 <= THRESHOLDS["compute_ms_per_frame"] else "fail", p95_ms=p95,
                 limit_ms=THRESHOLDS["compute_ms_per_frame"])


def evaluate_quantities(world, world_record, field, tables: dict, obj, phases: tuple[str, ...]) -> dict:
    """Per-run quantity gates, reported next to (not merged with) ``acceptance.evaluate``."""
    from .objects import HalfSpace

    frames = tables["frames"]
    signals = {"contact": np.asarray(frames["contact_present"], bool), "gap": np.asarray(frames["gap_mesh_m"])}
    states = _states_from_table(frames)
    from world.trajectory import PHASES

    plate = isinstance(obj, HalfSpace)
    press = tuple(phases) == PHASES                     # the plate / ball press program (not a stroke)
    g25 = g25_gap_mesh_matches_layer1(world, world_record, obj)
    gates = {
        "g14_vn_matches_program": (g14_vn_matches_program(world_record, field) if plate and press
                                   else _gate("n/a", reason="plate press only: on a curved object the per-pixel "
                                              "normal tilts, so vn is not the program's gap rate")),
        "g16_contact_point_on_object": g16_contact_point_on_object(world_record, field, obj),
        "g17_deepest_is_support": (g17_deepest_is_support(world, world_record, field) if plate and press
                                   else _gate("n/a", reason="plate press only")),
        "g25_gap_mesh_matches_layer1": g25,
        "g26_ttc_predicts_onset": (g26_ttc_predicts_onset(world, world_record, field, obj) if press
                                   else _gate("n/a", reason="press program only")),
        "g27_predicted_point_is_onset_point": g27_predicted_point_is_onset_point(world, world_record, field, obj),
        "g29_state_sequence": g29_state_sequence(world_record, states, phases, signals, g25=g25),
        "g31_events": g31_events(states, signals),
        "g33_compute_within_budget": g33_compute_within_budget(frames, field.grid),
    }
    applicable = [g for g in gates.values() if g["status"] != "n/a"]
    return {"thresholds_q": THRESHOLDS_Q, "gates": gates, "applicable": len(applicable),
            "passed": sum(g["status"] == "pass" for g in applicable),
            "all_passed": all(g["status"] == "pass" for g in applicable)}


def g35_pose_stream(t_in, world_record, field, expected_onset: int | None = None) -> dict:
    """G35: a pose-driven run keeps the input timestamps one for
    one, its onset equals the first negative-gap frame, the stream starts out of contact
    (otherwise the onset is not observable), and, when the bench gives its own contact
    frame (presses.jsonl contact), the onset equals it. Without that frame the external
    comparison is reported n/a, never counted as passed."""
    t_in = np.asarray(t_in)
    frames = field.tables["frames"]
    same_t = (len(world_record.t_s) == len(t_in) and np.array_equal(world_record.t_s, t_in)
              and len(frames["t_s"]) == len(t_in))
    neg = np.flatnonzero(world_record.commanded_gap_m < 0)
    onsets = np.flatnonzero(frames["event_onset"])
    detail = {"same_timestamps": bool(same_t), "onsets": onsets.tolist(),
              "first_negative_gap": int(neg[0]) if neg.size else None}
    if not same_t:
        return _gate("fail", reason="output frames are not the input samples", **detail)
    if world_record.commanded_gap_m[0] < 0 or (onsets.size and onsets[0] == 0):
        return _gate("fail", reason="onset not observable: stream must start out of contact", **detail)
    if not (len(onsets) == 1 and neg.size and onsets[0] == neg[0]):
        return _gate("fail", reason="onset differs from the first negative-gap frame", **detail)
    if expected_onset is None:
        detail["external_onset"] = {"status": "n/a", "reason": "no bench contact frame given"}
    else:
        ok = int(onsets[0]) == int(expected_onset)
        detail["external_onset"] = {"status": "pass" if ok else "fail", "expected": int(expected_onset)}
        if not ok:
            return _gate("fail", reason="onset differs from the bench contact frame", **detail)
    return _gate("pass", **detail)
