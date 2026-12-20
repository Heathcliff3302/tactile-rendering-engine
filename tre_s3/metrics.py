"""Evaluator-only aggregation. The independent force and point masks never come from predictions."""
from collections import Counter, defaultdict
import math
import numpy as np

from tre_hold import compare, pair_verdict, Unobservable
from .signals import check_output

CHANNELS = ("fz_n", "m2_m")


def segment_errors(obs, force, motion, scale):
    t, z = obs["t"], obs["z"]
    contact = z > 0
    phases = dict(contact=contact, loading=contact & (t < obs["start"]),
                  holding=contact & (t >= obs["start"]) & (t <= obs["stop"]),
                  releasing=contact & (t > obs["stop"]), free=~contact)
    fi, mi = obs["fi"], obs["mi"]
    errors = {}
    for phase, mask in phases.items():
        vf = mask[fi] & obs["force_valid"]
        vm = mask[mi, None] & obs["visible"]
        if not (vf.any() and vm.any()):
            raise Unobservable("No valid samples in " + phase)
        ef = force[fi][vf]-obs["fz"][vf]
        em = motion[mi][vm]-obs["m2"][vm]
        errors[phase] = dict(fz_n=float(np.sqrt(np.mean(ef**2))),
                             m2_m=float(np.sqrt(np.mean(np.sum(em**2, axis=-1)))),
                             nf=int(vf.sum()), nm=int(vm.sum()))
    return errors


def score_one(row, obs, f, u, scale, policy):
    name = "/".join((*row["family"], str(row["hold_s"]), row["material"]))
    info = dict(program=name, family="/".join(row["family"]), replica=row["replica"],
                position=row["family"][0], split=row["split"], material=row["material"])
    try:
        check_output(obs, f, u)
        phases = segment_errors(obs, f, u, scale)
        fi, start, stop = obs["fi"], obs["start"], obs["stop"]
        # Score the fully supported clean force clock. Missing noisy samples remain missing.
        hold = compare(obs["t"][fi], obs["fz"], f[fi], start, stop, policy)
        try:
            noisy = compare(obs["t"][fi], obs["force"], f[fi], start, stop, policy, obs["force_valid"])
        except Unobservable:
            noisy = None
        return dict(info, success=True, phases=phases, hold=hold, noisy_eligible=noisy is not None,
                    signed_E_n=hold["predicted"]["E"]-hold["reference"]["E"],
                    nrmse={k: phases["contact"][k]/scale[k] for k in CHANNELS})
    except (ValueError, IndexError, TypeError) as exc:
        return dict(info, success=False, reason=str(exc), invalid_prediction=not isinstance(exc, Unobservable))


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def mean(xs):
    return float(np.mean(list(xs)))


def aggregate(rows, getter):
    # Average replicas within program, programs within family, then families.
    return mean(mean(mean(getter(r) for r in replicas)
                     for replicas in group(family, "program").values())
                for family in group(rows, "family").values())


def block(rows, criteria):
    programs = group(rows, "program")
    bad = [k for k, v in programs.items() if not all(i["success"] for i in v)]
    valid = [r for r in rows if r["success"]]
    failed = len(rows)-len(valid)
    result = dict(replicas=len(rows), families=len(group(rows, "family")), programs=len(programs),
                  failed_replicas=failed, failed_programs=bad, success_rate=1-len(bad)/len(programs),
                  invalid_predictions=sum(bool(r.get("invalid_prediction")) for r in rows),
                  reasons=dict(Counter(r["reason"] for r in rows if not r["success"])),
                  hold_failed=sum(not r["hold"]["passed"] for r in valid), hold_passed=False)
    if not valid:
        return result
    result["hold_passed"] = not failed and not result["hold_failed"]
    result["nrmse"] = {k: aggregate(valid, lambda r: r["nrmse"][k]) for k in CHANNELS}
    result["phases"] = {p: {k: aggregate(valid, lambda r: r["phases"][p][k]) for k in CHANNELS}
                        for p in valid[0]["phases"]}
    result["positions"] = {pos: {k: aggregate(items, lambda r: r["nrmse"][k]) for k in CHANNELS}
                           for pos, items in group(valid, "position").items()}
    result["samples"] = {key: sum(i["phases"]["contact"][key] for i in valid) for key in ("nf", "nm")}
    result["worst_program"] = {k: max(group(valid, "program").items(),
                                      key=lambda pair: mean(r["nrmse"][k] for r in pair[1]))[0]
                               for k in CHANNELS}
    result["hold_failures"] = dict(Counter(fault for r in valid for fault in r["hold"]["failed"]))
    result["noisy_eligible"] = sum(r["noisy_eligible"] for r in valid)
    result["weak_ratios"] = {k: sum(r["hold"]["reference"][k] is None for r in valid) for k in ("Q","R")}
    result["hold_n"] = {}
    for k in ("E", "L", "D3", "D8", "D18", "shape", "tail_shape"):
        subset = [r for r in valid if k in r["hold"]["absolute_n"]]
        if not subset:
            continue
        by_program = {key: mean(r["hold"]["absolute_n"][k] for r in v)
                      for key, v in group(subset, "program").items()}
        worst = max(by_program, key=by_program.get)
        result["hold_n"][k] = dict(mean=aggregate(subset, lambda r: r["hold"]["absolute_n"][k]),
                                   median=float(np.median(list(by_program.values()))),
                                   worst=by_program[worst], program=worst, programs=len(by_program))
    result["bias_E_n"] = aggregate(valid, lambda r: r["signed_E_n"])
    result["ratios_pp"] = {}
    for key in ("R","Q"):
        determined = [r for r in valid if r["hold"]["ratios_pp"][key] is not None]
        result["ratios_pp"][key] = dict(
            mean=aggregate(determined, lambda r: r["hold"]["ratios_pp"][key]) if determined else None,
            eligible=len(determined), total=len(rows))
    result["q_outside_unit_interval"] = {kind:sum(
        r["hold"][kind]["Q"] is not None and not 0 <= r["hold"][kind]["Q"] <= 1
        for r in valid) for kind in ("reference","predicted")}
    result["hold_rmse_n"] = aggregate(valid, lambda r: r["hold"]["force_rmse_n"])
    return result


def dual(result, zero, criteria):
    return bool(result["success_rate"] >= criteria["minimum_rate"] and not result["invalid_predictions"]
                and result.get("nrmse") and all(result["nrmse"][k] < zero["nrmse"][k]
                and result["nrmse"][k] <= criteria["max_nrmse"] for k in CHANNELS))


def pairs(rows, cfg, policy):
    matched = defaultdict(dict)
    for row in rows:
        key = row["program"].rsplit("/", 1)[0]
        matched[key].setdefault(row["replica"], {})[row["material"]] = row
    out = {}
    for metric, (left, right) in cfg["pairs"].items():
        detail = {}
        for key, replicas in matched.items():
            checks = []
            for both in replicas.values():
                a, b = both[left], both[right]
                if not a["success"] or not b["success"]:
                    checks.append(dict(status="fail", reason="missing_prediction"))
                else:
                    checks.append(pair_verdict(a["hold"], b["hold"], metric, policy))
            statuses = {x["status"] for x in checks}
            status = "fail" if "fail" in statuses else ("pass" if statuses == {"pass"} else "insufficient")
            # Repeated noise cannot turn one clean program into three independent contrasts.
            detail[key] = dict(checks[0], status=status, replicas=len(checks),
                               reversed_or_tied=any(x.get("reversed_or_tied", False) for x in checks))
        counts = Counter(d["status"] for d in detail.values())
        out[metric] = dict(programs=len(detail), counts=dict(counts), detail=detail,
                           reversed_or_tied=sum(d["reversed_or_tied"] for d in detail.values()),
                           supported=bool(counts["pass"] and not counts["fail"]))
    return out


def select(entries, criteria, require_hold):
    valid = [r for r in entries if r["dual"] and r["repeatable"] and r["causal"]
             and (not require_hold or r["experience"])]
    if not valid:
        return None
    best = min(r["loss"] for r in valid)
    simple = next((r for r in valid if r["method"] == "B1"), None)
    if simple and best > (1-criteria["simplicity_margin"])*simple["loss"]:
        return simple
    ties = [r for r in valid if r["loss"] <= best + criteria["near_tie"]]
    return min(ties, key=lambda r: (r["latency_us"]["p95"], r["parameters"]))
