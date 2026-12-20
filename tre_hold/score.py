"""Piecewise linear integration on a common, independently validated hold clock."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np


class Unobservable(ValueError):
    """Reference coverage cannot support the requested contrast."""


@dataclass(frozen=True)
class Policy:
    windows: tuple
    min_difference_n: float
    max_gap_s: float
    signal_floor_n: float
    version: str

    def __post_init__(self):
        w = np.asarray(self.windows, dtype=float)
        if (w.shape != (4, 2) or not np.isfinite(w).all() or w[0, 0] != 0
                or np.any(w[:, 0] >= w[:, 1]) or np.any(w[1:, 0] < w[:-1, 1])):
            raise ValueError("Need four ordered, disjoint windows starting at zero")
        object.__setattr__(self, "windows", tuple(map(tuple, w.tolist())))
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Missing policy version")
        for x in (self.min_difference_n, self.max_gap_s, self.signal_floor_n):
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError("Positive finite policy scales required")

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @property
    def budget(self):
        # Two independent worst-case errors leave at least half the separation.
        return self.min_difference_n / 4


def _trace(t, f, start, stop, policy, valid):
    t, f = np.asarray(t, dtype=float), np.asarray(f, dtype=float)
    if (t.ndim != 1 or f.shape != t.shape or len(t) < 2 or not np.isfinite(t).all()
            or (np.diff(t) <= 0).any() or not np.isfinite([start, stop]).all()):
        raise ValueError("Invalid trace dimensions or time axis")
    if valid is None:
        valid = np.ones(t.shape, bool)
    valid = np.asarray(valid)
    if valid.shape != t.shape or valid.dtype.kind != 'b':
        raise ValueError("Expected a Boolean reference mask")
    if stop < start + policy.windows[2][1]:
        raise Unobservable("Short hold")
    end = min(stop, start + policy.windows[-1][1])
    if start < t[0] or stop > t[-1]:
        raise Unobservable("Missing support at a boundary")
    use = slice(np.searchsorted(t, start, side="right") - 1, np.searchsorted(t, end) + 1)
    ts, fs = t[use], f[use]
    if not valid[use].all() or not np.isfinite(fs).all():
        raise Unobservable("Invalid sample in scoring interval")
    if np.any(np.diff(ts) > policy.max_gap_s * (1 + 1e-12)):
        raise Unobservable("Gap inside hold")
    return ts - start, fs


def _clip(t, f, a, b):
    # Boundary rounding can differ by one ULP after subtracting a time origin.
    x = np.r_[a, t[(t > a) & (t < b)], b]
    return x, np.interp(x, t, f)


def _avg(t, f, a, b):
    x, y = _clip(t, f, a, b)
    return float(np.diff(x) @ ((y[1:] + y[:-1]) / 2) / (b - a))


def _rms(t, e, a, b):
    x, y = _clip(t, e, a, b)
    left, right = y[:-1], y[1:]
    # Exact integral of the squared linear interpolant, even on irregular clocks.
    return float(np.sqrt(np.diff(x) @ (left**2 + left * right + right**2) / (3 * (b - a))))


def measure(t, f, start, stop, policy, valid=None):
    x, y = _trace(t, f, start, stop, policy, valid)
    early, mid, late = [_avg(x, y, *w) for w in policy.windows[:3]]
    d3, d8 = early-mid, early-late
    tail = policy.windows[-1]
    d18 = early-_avg(x, y, *tail) if stop >= start + tail[1] else None
    return dict(E=early, M=mid, L=late, D3=d3, D8=d8, D18=d18,
                R=d8/early if early > policy.signal_floor_n else None,
                Q=d3/d8 if d8 > policy.signal_floor_n else None)


def compare(t, reference, prediction, start, stop, policy, valid=None):
    """Score an externally fixed interval. A bad prediction cannot mask its own failure."""
    ref = measure(t, reference, start, stop, policy, valid)
    try:
        got = measure(t, prediction, start, stop, policy, valid)
    except (ValueError, TypeError):
        return dict(passed=False, failed=["prediction"], reference=ref, predicted=None)
    x, err = _trace(t, np.asarray(prediction)-np.asarray(reference), start, stop, policy, valid)
    delta_err = (got["E"] - ref["E"]) - err
    limit = policy.windows[2][1]
    end = min(stop-start, policy.windows[-1][1])
    absolute = {k: abs(ref[k]-got[k]) for k in ("E","L","D3","D8","D18") if ref[k] is not None}
    absolute["shape"] = _rms(x, delta_err, 0, limit)
    if end > limit + 1e-12:
        absolute["tail_shape"] = _rms(x, delta_err, limit, end)
    failed = [k for k, val in absolute.items() if not math.isfinite(val) or val > policy.budget + 1e-12]
    ratios = {k: (100*abs(ref[k]-got[k]) if ref[k] is not None and got[k] is not None else None)
              for k in ("R","Q")}
    for k in ratios:
        if ref[k] is not None and got[k] is None:
            failed.append(k+"_missing")
    return dict(passed=not failed, failed=failed, reference=ref, predicted=got,
                absolute_n=absolute, ratios_pp=ratios, force_rmse_n=_rms(x,err,0,end))


def pair_verdict(a, b, metric, policy, *, uncertainty_pair=0., uncertainty_single=0.):
    """Two compare() reports. Strong timing pairs require matched early and late levels."""
    if metric not in ("D3","D8","D18"):
        raise ValueError("Expected a drop metric")
    if not all(math.isfinite(v) and v >= 0 for v in (uncertainty_pair,uncertainty_single)):
        raise ValueError("Invalid uncertainty")
    ra, rb = a["reference"], b["reference"]
    if ra[metric] is None or rb[metric] is None:
        return dict(status="insufficient", reason="missing_window")
    if metric=="D3" and any(abs(ra[k]-rb[k]) > policy.budget+1e-12 for k in ("E","L")):
        return dict(status="insufficient", reason="unmatched_endpoints")
    gap = ra[metric] - rb[metric]
    if abs(gap)-uncertainty_pair < policy.min_difference_n-1e-12:
        return dict(status="insufficient", reason="weak_pair", reference_gap_n=gap)
    if any(item["predicted"] is None for item in (a,b)):
        return dict(status="fail", reason="prediction")
    pred_gap = a["predicted"][metric] - b["predicted"][metric]
    reverse = pred_gap * gap <= 0
    ok = (not reverse and abs(pred_gap)+1e-12 >= abs(gap)/2 and
          all(v["passed"] and v["absolute_n"][metric]+uncertainty_single <= policy.budget+1e-12
              for v in (a,b)))
    return dict(status="pass" if ok else "fail", reference_gap_n=gap,
                predicted_gap_n=pred_gap, reversed_or_tied=reverse)
