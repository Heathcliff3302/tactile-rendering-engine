"""Match motion to observations once, without interpolating the observations."""
import numpy as np
from scipy.spatial.transform import Rotation


def _breaks(t, gap):
    # Allow endpoint subtraction to round by one representable step per endpoint.
    rounding = np.abs(np.spacing(t))
    return np.diff(t) > gap + rounding[:-1] + rounding[1:]


def _segments(t, valid, gap, *parents):
    start = _breaks(t, gap) | ~valid[:-1]
    for parent in parents:
        start |= parent[1:] != parent[:-1]
    return np.where(valid, np.cumsum(valid & np.r_[True, start]), 0)


def _pose_at(arrays, target):
    t = arrays["pose_t_s"]
    raw_segment = arrays["pose_raw_segment"]
    pos, quat = arrays["pose_pos_m"], arrays["pose_quat_wxyz"]
    right = np.searchsorted(t, target).clip(0, len(t) - 1)
    left = (right - 1).clip(0)
    exact = t[right] == target
    between = ((target > t[left]) & (target < t[right]) &
               (raw_segment[left] == raw_segment[right]) & (raw_segment[right] > 0))
    segment = np.where(exact | between, raw_segment[right], 0)
    p = np.full((len(target), 3), np.nan)
    q = np.full((len(target), 4), np.nan)
    p[exact], q[exact] = pos[right[exact]], quat[right[exact]]
    if np.any(between):
        lo, hi = left[between], right[between]
        weight = ((target[between] - t[lo]) / (t[hi] - t[lo]))[:, None]
        p[between] = (1 - weight) * pos[lo] + weight * pos[hi]
        # One independent rotation pair per interval, including across sign flips.
        first = Rotation.from_quat(quat[lo], scalar_first=True)
        last = Rotation.from_quat(quat[hi], scalar_first=True)
        delta = (first.inv() * last).as_rotvec()
        q[between] = (first * Rotation.from_rotvec(weight * delta)).as_quat(scalar_first=True)
    return p, q, segment


def _point_segments(a, gap):
    t, valid = a["point_t_s"], a["point_observed"]
    frame = np.cumsum(np.r_[True, np.diff(t) > 0])
    order = np.argsort(a["point_id"], kind="stable")
    # The same point advances one frame per successive row in this ordering.
    # A change in the frame index minus row number detects an omitted row.
    skipped = frame[order] - np.arange(len(t))
    segment = np.empty(len(t), dtype=np.int64)
    segment[order] = _segments(t[order], valid[order], gap, a["point_id"][order],
                               a["reference_id"][order], skipped)
    paired = np.empty_like(segment)
    paired[order] = _segments(t[order], a["point_pair_valid"][order], gap,
                              segment[order], a["point_pose_segment"][order])
    return segment, paired


def _hold(a, policy, warnings, force_gap):
    """Choose the first sustained stationary contact by motion alone, then check support."""
    t, pos, seg = a["pose_t_s"], a["pose_pos_m"], a["pose_raw_segment"]
    contact = (seg > 0) & (pos[:, 2] < policy["contact_z_m"])
    motion = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    stable = (contact[:-1] & contact[1:] & (seg[1:] == seg[:-1])
              & (motion <= policy["velocity_mps"] * np.diff(t)))
    edges = np.flatnonzero(np.diff(np.r_[False, stable, False]))
    for i, j in edges.reshape(-1, 2):
        start, end = float(t[i]), float(t[j])
        if end < start + policy["min_s"]:
            continue
        drift = np.linalg.norm(pos[i:j+1] - pos[i], axis=1)
        if drift.max() > policy["drift_m"]:
            warnings.append("Stable-speed interval exceeds the allowed positional drift")
            continue
        ft, pair = a["t_s"], a["pair_segment"]
        left = np.searchsorted(ft, start, side="right") - 1
        right = np.searchsorted(ft, end)
        if not (left < 0 or right == len(ft) or pair[left] == 0 or pair[left] != pair[right]):
            return start, end
        # v0.1.3: a stop-and-read rig measures pose only while stationary, so the measured segment begins and ends
        # with the hold itself. Accept when every force sample inside [start, end] is paired within one pair segment
        # spanning the run, and no measured stationary contact continues across a pose break at either end.
        lo, hi = np.searchsorted(ft, start, side="left"), np.searchsorted(ft, end, side="right")
        inside = pair[lo:hi]
        if (hi - lo < 2 or (inside == 0).any() or (inside != inside[0]).any()
                or ft[hi - 1] - ft[lo] < policy["min_s"] - 2 * force_gap):
            warnings.append("Continuous force and pose support is missing across the hold")
            return None, None
        if _interrupted(seg, contact, pos, i, j, policy["drift_m"]):
            warnings.append("Stationary contact continues across a pose gap at the hold boundary")
            return None, None
        return start, end
    warnings.append("No qualifying stationary contact in the raw pose stream")
    return None, None


def _interrupted(seg, contact, pos, i, j, drift):
    """True when the nearest valid pose across a break at either end of rows i..j is still in contact within drift."""
    for k, step in ((i, -1), (j, 1)):
        n = k + step
        if not 0 <= n < len(seg) or seg[n] == seg[k]:
            continue
        while 0 <= n < len(seg) and seg[n] == 0:
            n += step
        if 0 <= n < len(seg) and contact[n] and np.linalg.norm(pos[n] - pos[k]) <= drift:
            return True
    return False


def _counts(mask):
    return dict(valid=int(mask.sum()), total=len(mask), fraction=float(mask.mean()) if len(mask) else None)


def align(a, spec):
    gap = spec["max_gap_s"]
    a["pose_raw_segment"] = _segments(a["pose_t_s"], a["pose_raw_valid"], gap["pose"])
    a["force_segment"] = _segments(a["t_s"], a["force_valid"], gap["force"])
    a["pos_m"], a["quat_wxyz"], a["pose_segment"] = _pose_at(a, a["t_s"])
    a["pose_valid"] = a["pose_segment"] > 0
    a["pair_valid"] = a["force_valid"] & a["pose_valid"]
    a["pair_segment"] = _segments(a["t_s"], a["pair_valid"], gap["force"], a["pose_segment"])
    coverage = {key: _counts(a[key + "_valid"]) for key in ("pose_raw", "force", "lateral", "pose", "pair")}
    warnings = []
    for key in ("pose_raw", "force", "pair"):
        if a[key + "_segment"].max() > 1:
            warnings.append(f"Discontinuous {key} stream")
    if np.any(np.bincount(a["pose_raw_segment"])[1:] == 1):
        warnings.append("Singleton pose segments cannot supply replay velocity")
    if not a["pair_valid"].all():
        warnings.append("Some force timestamps lack valid paired observations")
    if spec["has_points"]:
        times, frame = np.unique(a["point_t_s"], return_inverse=True)
        pos, quat, segment = _pose_at(a, times)
        a["point_pos_m"], a["point_quat_wxyz"] = pos[frame], quat[frame]
        a["point_pose_segment"] = segment[frame]
        a["point_pair_valid"] = a["point_observed"] & (a["point_pose_segment"] > 0)
        a["point_segment"], a["point_pair_segment"] = _point_segments(a, gap["points"])
        coverage["points"] = _counts(a["point_observed"])
        coverage["point_pair"] = _counts(a["point_pair_valid"])
        count = len(np.unique(a["point_id"]))
        total = len(times) * count
        coverage["point_grid"] = dict(total=total, missing_rows=total - len(frame),
                                      fraction=int(a["point_observed"].sum()) / total)
        if total > len(frame):
            warnings.append("Point IDs are absent from some supplied frames")
        if a["point_segment"].max() > count:
            warnings.append("Discontinuous point tracks or reference changes")
        if not a["point_pair_valid"].all():
            warnings.append("Some point rows lack a direct observation or pose support")
    start, end = _hold(a, spec["hold"], warnings, gap["force"])
    if start is not None:
        on_hold = (a["t_s"] >= start) & (a["t_s"] <= end)
        coverage["hold_pair"] = _counts(a["pair_valid"][on_hold])
        if spec["has_points"]:
            on_hold = (a["point_t_s"] >= start) & (a["point_t_s"] <= end)
            coverage["hold_point_pair"] = _counts(a["point_pair_valid"][on_hold])
    return dict(hold_start_s=start, hold_end_s=end, eligible_hold=start is not None,
                coverage=coverage, warnings=warnings)
