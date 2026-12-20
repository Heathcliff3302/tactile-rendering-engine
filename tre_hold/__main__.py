"""Check a supplied scoring policy against deterministic mathematical controls."""
from argparse import ArgumentParser
import json
import numpy as np
from .score import Policy, Unobservable, compare, pair_verdict


def controls(policy):
    w = np.array(policy.windows)
    end = float(w[-1,1])
    # Dimensionless analytic controls, scaled solely by the operator's policy.
    unit = policy.min_difference_n
    k = max(100, int(np.ceil(4 * end / policy.max_gap_s)))
    t = np.linspace(0.,end,k+1)
    stop = t[-1]
    u = (t - w[0,1])/(w[2,0]-w[0,1])
    ramp = np.clip(u,0,1)
    early = max(unit*50,policy.signal_floor_n*20)
    extent = early/5
    fast = early-extent*(1-(1-ramp)**5)
    slow = early-extent*ramp**5
    flat = np.full_like(t,early)
    def check(x,y):
        return compare(t,x,y,0.,stop,policy)
    clean_fast, clean_slow = check(fast,fast), check(slow,slow)
    swapped, back = check(fast,slow),check(slow,fast)
    gap = pair_verdict(swapped, back, "D3", policy)
    shifted = check(fast,fast+unit)
    surge = fast.copy()
    burst = (t >= w[1,0]) & (t < w[1,1])
    phase = (t[burst] - w[1,0]) / (w[1,1] - w[1,0])
    surge[burst] += extent * np.sin(2 * np.pi * phase)
    null = fast.copy()
    null[len(null)//2] = np.nan
    invalid = np.ones(len(t), bool)
    invalid[len(t)//2] = False
    checks = {
        "clean":clean_fast["passed"] and clean_slow["passed"],
        "elastic":check(flat,flat)["passed"],
        "flat_rejected":"D8" in check(fast,flat)["failed"],
        "scale_rejected":"E" in check(fast,fast/2)["failed"],
        "offset_rejected":"E" in shifted["failed"] and "D8" not in shifted["failed"],
        "matched_endpoints":"D8" not in swapped["failed"] and "E" not in swapped["failed"],
        "timing_veto":"D3" in swapped["failed"] and gap["status"]=="fail" and gap["reversed_or_tied"],
        "timing_positive":pair_verdict(clean_fast,clean_slow,"D3",policy)["status"]=="pass",
        "weak_pair":pair_verdict(clean_fast,clean_fast,"D8",policy)["status"]=="insufficient",
        "invalid_prediction":check(fast,null)["failed"]==["prediction"],
        "shape_veto":"shape" in check(fast,surge)["failed"],
    }
    try:
        compare(t,fast,fast,0.,stop,policy,valid=invalid)
        checks["reference_gap"] = False
    except Unobservable:
        checks["reference_gap"] = True
    return checks


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    policy = Policy.read(parser.parse_args().policy)
    results = controls(policy)
    print(json.dumps(dict(budget_n=policy.budget,checks=results),indent=2))
    raise SystemExit(0 if all(results.values()) else 1)
