"""Pre-blind controls on a separate pilot trajectory and synthetic mathematics."""
from copy import deepcopy
import numpy as np
from tre_hold import compare, pair_verdict

from .hidden import integrate, solve
from .plan import identifiable, summary
from .signals import check_output, hold_bounds, inputs, observation, valid_motion


def rejected(fn, *args):
    try:
        fn(*args)
    except (ValueError, PermissionError):
        return True
    return False


def lag(t, a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        raise ValueError("Clock probe has no variation")
    lags = np.correlate(b, a, mode="full")
    return float((np.argmax(lags)-len(a)+1)*np.median(np.diff(t)))


def validate(cfg, policy, runner, rows):
    checks = {}
    pilot, criteria = cfg["pilot"], cfg["criteria"]
    design = deepcopy(cfg)
    design["design"].update(positions_m={"p":pilot["position_m"]}, depths_m={"d":pilot["depth_m"]},
                            speeds_mps={"v":pilot["speed_mps"]})
    family = ("p", "d", "v")
    hold = pilot["hold_s"]
    rng = np.random.default_rng(cfg["seed"])
    records, errors = {}, {}
    for name, card in [("rigid", None), *cfg["cards"].items()]:
        low = solve(design, family, hold, card)
        high = solve(design, family, hold, card, refinement=2)
        t = low["t"]
        start, stop = hold_bounds(t, low["depth"], criteria, policy)
        diff = compare(t, low["fz"], high["fz"], start, stop, policy)
        errors[name] = dict(hold_n=diff["absolute_n"], imbalance_n=low["imbalance_n"],
                            max_point_m=float(np.linalg.norm(low["m2"]-high["m2"], axis=-1).max()))
        records[name] = low
    tol = criteria["solver_atol"]
    checks["convergence"] = all(max(e["hold_n"].values()) <= policy.budget*criteria["numerical_fraction"]
                                and e["max_point_m"] <= criteria["displacement_budget_m"]*criteria["numerical_fraction"]
                                for e in errors.values())
    checks["equilibrium"] = all(e["imbalance_n"] < tol for e in errors.values())
    law = cfg["finger"]
    step = np.full((len(t), 1), pilot["depth_m"])
    press = integrate(step, t[1], law, None)[0][:, 0] / pilot["depth_m"]
    decay = np.exp(-t[:, None]/np.asarray(law["tau_s"]))
    known = np.array([law["equilibrium_pa_m"], *law["branches_pa_m"]])
    basis = np.column_stack((np.ones_like(t), decay))
    recovered = np.linalg.lstsq(basis, press, rcond=None)[0]
    checks["step"] = np.allclose(press, basis @ known, rtol=tol, atol=tol)
    checks["known_moduli"] = np.allclose(recovered, known, rtol=tol, atol=tol)
    elastic = dict(law, branches_pa_m=np.zeros_like(law["branches_pa_m"]))
    checks["elastic"] = np.ptp(integrate(step, t[1], elastic, elastic)[0]) < tol
    raw = records["rigid"]
    obs = observation(design, dict(family=family, material="rigid"), raw, rng, policy)
    f, u = raw["fz"], raw["m2"]
    checks["free"] = bool(np.all(f[raw["depth"]<=0] == 0) and np.all(u[raw["depth"]<=0] == 0))
    checks["unilateral"] = all(np.min(r["fz"]) >= 0 for r in records.values())
    checks["clean"] = compare(t, f, f, start, stop, policy)["passed"]
    checks["noisy"] = (np.any(~obs["visible"]) and np.any(~obs["force_valid"])
                       and np.nanstd(obs["force"]-obs["fz"]) > 0)
    half = compare(t, f, f/2, start, stop, policy)
    checks["half"] = "E" in half["failed"] and "D8" in half["failed"] and half["ratios_pp"]["R"] < tol
    a, b = [records[k]["fz"] for k in cfg["pairs"]["D3"]]
    positives = {metric:pair_verdict(*(compare(t, records[k]["fz"], records[k]["fz"], start,
                       stop, policy) for k in pair), metric, policy) for metric,pair in cfg["pairs"].items()}
    swap = pair_verdict(compare(t, a, b, start, stop, policy),
                        compare(t, b, a, start, stop, policy), "D3", policy)
    checks["swap_timing"] = swap["status"] == "fail" and swap.get("reversed_or_tied", False)
    dynamic = records[cfg["pairs"]["D8"][1]]["fz"]
    flat = np.full_like(t, np.interp(start, t, dynamic))
    checks["flat"] = {"D3","D8"}.issubset(compare(t, dynamic, flat, start, stop, policy)["failed"])
    checks["material_amplitude"] = positives["D8"]["status"] == "pass"
    checks["material_timing"] = positives["D3"]["status"] == "pass"
    sensors = cfg["sensors"]
    ramp = np.clip((t-start)/(stop-start), 0, 1)
    checks["pose_backoff"] = rejected(hold_bounds, t, raw["depth"]-sensors["backoff_m"]*ramp, criteria, policy)
    checks["meter_drift"] = "D8" in compare(t, f, f-ramp*sensors["drift_n"], start, stop, policy)["failed"]
    checks["negative_force"] = rejected(check_output, obs, -f, u)
    checks["wrong_axis"] = rejected(check_output, obs, np.column_stack((f, f)), u)
    checks["deleted_frame"] = rejected(check_output, obs, f[:-1], u)
    checks["missing_point"] = not valid_motion(np.nan_to_num(obs["motion"]), obs["visible"])
    covered = dict(obs, motion=np.full_like(obs["motion"], np.nan), visible=np.zeros_like(obs["visible"]))
    check_output(covered, f, u)
    checks["occlusion"] = (np.any(f>0) and not np.any(covered["visible"])
                           and all(np.array_equal(v, inputs(covered)[k]) for k,v in inputs(obs).items()))
    gap = np.ones(len(t), bool)
    gap[np.searchsorted(t, start)] = False
    checks["missing_hold"] = rejected(compare, t, f, f, start, stop, policy, gap)
    clock = t[obs["fi"]]
    injected = sensors["sync_delay_s"]
    sync = np.interp(clock-injected, clock, obs["fz"], left=0)
    lags = [lag(clock, obs["fz"], signal) for signal in (obs["fz"], sync)]
    checks["delay"] = abs(lags[0]) < tol and abs(lags[1]-injected) <= np.median(np.diff(clock))
    checks["prefix_leak"] = rejected(summary, [*rows, dict(rows[0], split="deliberate_leak")])
    checks["guard"] = runner.call("guard", [], probe="candidate.py")
    checks["no_labels"] = rejected(runner.call, "predict", [dict(inputs(obs), target=f)])
    train = [r for r in rows if r["split"]=="train"]
    single = [r for r in train if r["family"][2] == train[0]["family"][2]]
    checks["rate_identification"] = identifiable(train, cfg["design"]) and not identifiable(single, cfg["design"])
    # Mirror the point layout and the contact. Test the support with a displaced load.
    mirror = deepcopy(design)
    mirror["design"]["positions_m"]["p"] *= -1
    mirror["geometry"]["points_m"] = np.array(design["geometry"]["points_m"])*[-1, 1]
    mirrored = solve(mirror, family, hold, None)
    checks["mirror"] = np.allclose(mirrored["m2"], u*[-1, 1], atol=tol, rtol=tol)
    axis = deepcopy(design)
    axis["geometry"]["points_m"] = [[pilot["position_m"],0.]]
    checks["symmetry_axis"] = np.max(abs(solve(axis, family, hold, None)["m2"])) < tol
    far = deepcopy(design)
    far["design"]["positions_m"]["p"] = cfg["geometry"]["support_m"]
    shifted = solve(far, family, hold, None)
    checks["geometry"] = "E" in compare(t, shifted["fz"], f, start, stop, policy)["failed"]
    checks["redistribution"] = np.ptp(records[cfg["pairs"]["D8"][1]]["m2"][(t>=start)&(t<=stop)],
                                       axis=0).max() > tol
    doc = dict(checks={k:bool(v) for k,v in checks.items()}, pilot_convergence=errors, pairs=positives,
               delay_detected_s=lags, timing_swap=swap, step_relative_error=float(np.max(abs(recovered/known-1))))
    return doc, inputs(obs)
