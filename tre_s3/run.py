"""One-way rehearsal from pre-registration through a single frozen blind batch."""
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import tre_hold

from .controls import validate
from .hidden import solve
from .isolation import PUBLIC, TRAINING, Runner
from .metrics import block, dual, group, pairs, score_one, select
from .plan import identifiable, read, save, schedule, sha, summary
from .signals import inputs, observation, scale


def sources():
    return {p.parent.name + "/" + p.name: sha(p) for base in (Path(__file__).parent,
            Path(tre_hold.__file__).parent) for p in base.glob("*.py")}


def bundle(path, arrays):
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def generate(cfg, policy, rows, private):
    rng = np.random.default_rng(cfg["seed"])
    cache, data = {}, []
    clean, observations = {}, {}
    for i, row in enumerate(rows):
        key = (row["family"], row["hold_s"], row["material"])
        if key not in cache:
            card = cfg["cards"].get(row["material"])
            raw = solve(cfg, row["family"], row["hold_s"], card)
            cache[key] = raw
            clean.update({f"{i}_{k}": v for k, v in raw.items()})
        obs = observation(cfg, row, cache[key], rng, policy)
        data.append((row, obs))
        observations.update({f"{i}_{k}": v for k, v in obs.items() if k not in ("fz", "m2")})
    bundle(private/"clean.npz", clean)
    bundle(private/"observations.npz", observations)
    return data


def inventory(folder):
    return {p.name: sha(p) for p in folder.iterdir() if p.is_file()}


def assess(data, prediction, normal, policy):
    return [score_one(row, obs, prediction[f"f{i}"], prediction[f"u{i}"], normal, policy)
            for i, (row, obs) in enumerate(data)]


def timing(ns):
    return dict(zip(("p50","p95"), (np.percentile(ns, [50,95])/1000).tolist()))


def prefix(runner, model, pilot, tol):
    # The same complete past with a changed future clock, early release and geometry.
    n = len(pilot["t"])//2
    short = dict(pilot, t=pilot["t"][:n], z=pilot["z"][:n])
    alt = {**pilot, "t": pilot["t"].copy(), "z": pilot["z"].copy()}
    alt["t"][n:] += np.diff(alt["t"])[-1]
    alt["z"][n:] = -np.abs(alt["z"][n:])
    pred = runner.call("probe", [pilot, alt, short], model=model)
    return all(np.allclose(pred[k+"0"][:n], pred[k+i][:n], atol=tol, rtol=0)
               for i in ("1","2") for k in ("f","u","s"))


def controls_on_material(runner, data, model, normal, cfg, policy):
    # Development-only counterfactuals. The finger fit remains fixed.
    cards = {r["material"]:o["card"] for r, o in data}
    other = {a:b for pair in cfg["pairs"].values() for a,b in (pair,pair[::-1])}
    queries = []
    for r, o in data:
        q = inputs(o)
        static = q["card"].copy()
        static[1:3] = 0
        if static.size > 3:
            # Canonical inactive poles carry no information about the original object.
            static[3:] = np.ones_like(static[3:])
        swapped = q["card"].copy()
        swapped[1:] = cards[other[r["material"]]][1:]
        queries.extend([dict(q, card=static), dict(q, card=swapped)])
    y = runner.call("predict", queries, model=model)
    tests = {}
    for j, kind in enumerate(("static", "swapped")):
        out = {f"{k}{i}":y[f"{k}{2*i+j}"] for k in ("f","u") for i in range(len(data))}
        tests[kind] = pairs(assess(data, out, normal, policy), cfg, policy)
    i, j = next((i, j) for i, (a, _) in enumerate(data) for j, (b, _) in enumerate(data)
                if a["hold_s"] == b["hold_s"] and [a["material"],b["material"]] == cfg["pairs"]["D8"])
    a, b = queries[2*i], queries[2*j]
    tests["indistinguishable"] = bool(all(np.array_equal(a[k], b[k]) for k in a)
        and np.array_equal(y[f"f{2*i}"], y[f"f{2*j}"]) and np.array_equal(y[f"u{2*i}"], y[f"u{2*j}"])
        and not np.array_equal(data[i][1]["fz"],data[j][1]["fz"]))
    return tests


def develop(runner, data, pilot, cfg, normal, policy, dest):
    criteria = cfg["criteria"]
    train = [inputs(o, training=True) for row,o in data if row["split"] == "train"]
    dev = [(row,o) for row,o in data if row["split"] == "dev"]
    queries = [inputs(o) for _,o in dev]
    available = cfg["fit"]["configurations"]
    entries = []
    for method in ("B0","B1","P","R"):
        if not 0 < len(available[method]) <= criteria["max_configs"]:
            raise ValueError("Configuration budget")
        for idx, taus in enumerate(available[method]):
            label = f"{method}-{idx}"
            print("development", label, flush=True)
            timings, difference = [], 0.
            for trial in range(criteria["runs"]):
                model = runner.call("train",train,method=method,taus=taus)
                pred = runner.call("predict",queries,model=model)
                timings.extend(pred.pop("ns"))
                if trial == 0:
                    first, fitted = pred, model
                else:
                    if fitted != model:
                        raise ValueError("Different fit in fixed-seed rerun")
                    difference = max(difference, max(float(np.max(abs(first[k]-pred[k]))) for k in first))
            scores = assess(dev, first, normal, policy)
            save(dest/(label+".json"), scores)
            rigid = block([r for r in scores if r["material"] == "rigid"], criteria)
            material = [r for r in scores if r["material"] != "rigid"]
            challenge = pairs(material,cfg,policy)
            qualified = rigid["hold_passed"] and all(p["supported"] for p in challenge.values())
            if cfg.get("protocol") == "transfer-v2":
                qualified = qualified and all(r["success"] and r["hold"]["passed"] for r in material)
            if method == "B0":
                zero = rigid
            entry = dict(method=method, id=label, model=model, rigid=rigid, pairs=challenge,
                         material=block(material,criteria), repeat_max_abs=difference,
                         repeatable=difference <= criteria["repeat_tolerance"],
                         causal=prefix(runner, model, pilot, criteria["solver_atol"]),
                         parameters=len(model["weights"])+len(taus)+int(method!="B0"),
                         latency_us=timing(timings), dual=dual(rigid,zero,criteria),
                         loss=max(rigid["nrmse"].values()), experience=qualified)
            entries.append(entry)
    return entries


def stability(runner, data, model):
    """Fixed configuration, independent noisy training replicas. No blind input."""
    fits, times, boundaries = [], [], []
    training = [(r,o) for r,o in data if r["split"] == "train"]
    for replica in sorted({r["replica"] for r,o in training}):
        subset = [inputs(o,training=True) for r,o in training if r["replica"] == replica]
        fit = runner.call("train",subset,method=model["method"],taus=model["taus"])
        fits.append([*fit["weights"], fit["gain"]])
        times.append(fit["taus"])
        boundaries.append(fit.get("at_bound", []))
    return dict(coefficients=fits, ranges=np.ptp(fits,axis=0).tolist(),
                time_constants_s=times, time_boundaries=boundaries,
                on_nonnegative_boundary=bool(np.any(np.asarray(fits)==0)),
                fit="bounded variable projection" if "at_bound" in model else "linear projection")


def blind_summary(scores, zeros, cfg, policy, pred):
    result = {}
    criteria = cfg["criteria"]
    for split, rows in group(scores, "split").items():
        rigid = block([r for r in rows if r["material"]=="rigid"], criteria)
        material = [r for r in rows if r["material"]!="rigid"]
        challenge = pairs(material,cfg,policy)
        zero = block([r for r in zeros if r["split"]==split and r["material"]=="rigid"],criteria)
        ns = [pred["ns"][i] for i, r in enumerate(scores) if r["split"]==split]
        result[split] = dict(rigid=rigid, zero_nrmse=zero["nrmse"], dual=dual(rigid,zero,criteria),
                             material=block(material,criteria), pairs=challenge, latency_us=timing(ns),
                             experience=rigid["hold_passed"] and all(p["supported"] for p in challenge.values()))
    return result


def run(cfg, policy, dest, rows):
    transfer = cfg.get("protocol") == "transfer-v2"
    if schedule(cfg) != rows or not identifiable([r for r in rows if r["split"] == "train"],cfg["design"]):
        raise ValueError("Rate effect not identifiable")
    private = dest/"private"
    private.mkdir()
    runner = Runner(dest/"worker", cfg)
    dev = dest/"development"
    dev.mkdir()
    dependencies = sources()
    save(private/"plan.json", cfg)
    save(private/"policy.json", asdict(policy))
    decision = ("development hold qualification required before one blind batch" if transfer else
                "hold-qualified winner or diagnostic dual winner if none qualifies")
    save(dest/"registration.json", dict(sources=dependencies, python=platform.python_version(),
         protocol=cfg.get("protocol","moment-v1"), scipy=scipy.__version__,
         numpy=np.__version__, schedule_sha256=sha(dest/"schedule.json"), schedule=summary(rows),
         public=PUBLIC, training_only=TRAINING, config=inventory(private), candidate=runner.digest,
         inference="offline causal replay", force="world +z N", motion="reference plane m",
         decision=decision,
         speed_extrapolation=cfg["design"]["speeds_mps"][cfg["design"]["held_speed"]] >
         max(cfg["design"]["speeds_mps"][r["family"][2]] for r in rows if r["split"]=="train"),
         expected_rejections=["reversed force","mixed axes","deleted frame","invalid point",
                              "split leak","file read","extra input","retreat","force drift",
                              "missing hold","half scale","temporal swap","constant force"]))
    controls, pilot = validate(cfg, policy, runner, rows)
    if transfer:
        other = deepcopy(cfg)
        other["pilot"]["speed_mps"] = cfg["pilot"]["extra_speed_mps"]
        extra, _ = validate(other, policy, runner, rows)
        controls["faster_pilot"] = extra
        controls["checks"]["faster_pilot"] = all(extra["checks"].values())
    save(dest/"controls.json", controls)
    if not all(controls["checks"].values()):
        raise ValueError("Failed independent controls, see controls.json")
    print("controls passed, generating private synthetic observations",flush=True)
    data = generate(cfg, policy, rows, private)
    seal = inventory(private)
    save(dest/"seal.json", seal)
    normal = scale([obs for r,obs in data if r["split"]=="train"],cfg)
    development_data = [(r,o) for r,o in data if r["split"] in {"train","dev"}]
    entries = develop(runner,development_data,pilot,cfg,normal,policy,dev)
    save(dev/"methods.json",entries)
    default = select(entries,cfg["criteria"],False)
    endorsed = select(entries,cfg["criteria"],True)
    chosen = endorsed if transfer else (endorsed or default)
    if chosen is None:
        save(dest/"report.json", dict(status="no_eligible_method", blind_run=False,
             dual_choice=default["id"] if default else None, experience_choice=None,
             development=inventory(dev), scale=normal))
        return 1
    model = chosen["model"]
    save(dev/"stability.json",stability(runner,development_data,model))
    counters = controls_on_material(runner, [(r,o) for r,o in development_data if r["split"]=="dev" and r["material"]!="rigid"],
                                    model,normal,cfg,policy)
    save(dev/"material_controls.json",counters)
    if not counters["indistinguishable"]:
        raise ValueError("Identical-input negative control failed")
    if transfer:
        # Require identical priors to collapse the response and exchanged dynamics to
        # reverse both strong contrasts before any blind query leaves this process.
        if (not all(p["reversed_or_tied"] == p["programs"] for p in counters["swapped"].values())
                or any(p["supported"] for p in counters["static"].values())):
            save(dest/"report.json", dict(status="material_controls_failed", blind_run=False,
                                          development=inventory(dev)))
            return 1
        print("development hold and material gates passed",flush=True)
    lock = dict(dual_choice=default["id"] if default else None,
                experience_choice=endorsed["id"] if endorsed else None, selected=chosen["id"],
                model=model, scale=normal, development=inventory(dev), inputs=inventory(dest))
    save(dest/"lock.json",lock)
    frozen = inventory(dest)
    blind = [(row,obs) for row,obs in data if row["split"] not in {"train","dev"}]
    if (sources()!=dependencies or inventory(private)!=seal or
            sha(dest/"schedule.json") != read(dest/"registration.json")["schedule_sha256"]):
        raise ValueError("Changed evidence before blind batch")
    print("locked",chosen["id"],"single blind batch",len(blind),flush=True)
    try:
        pred = runner.call("predict",[inputs(obs) for _,obs in blind],model=model)
    except (subprocess.TimeoutExpired, RuntimeError) as exc:
        save(dest/"report.json",dict(status="blind_execution_failed",reason=type(exc).__name__,
                                     failed_replicas=len(blind)))
        return 1
    bundle(private/"predictions.npz",pred)
    pred_sha = sha(private/"predictions.npz")
    save(dest/"prediction.json",dict(lock=sha(dest/"lock.json"), sha256=pred_sha, count=len(blind)))
    if (inventory(private)!={**seal,"predictions.npz":pred_sha} or sources()!=dependencies
            or inventory(dev)!=lock["development"] or any(sha(dest/k)!=v for k,v in frozen.items())):
        raise ValueError("Changed evidence after prediction")
    scores = assess(blind,pred,normal,policy)
    zeros = [score_one(r,o,np.zeros_like(o["t"]),np.zeros((len(o["t"]),len(o["points"]),2)),normal,policy)
             for r,o in blind if r["material"]=="rigid"]
    blocks = blind_summary(scores,zeros,cfg,policy,pred)
    save(private/"scores.json",scores)
    dual_ok = all(x["dual"] for x in blocks.values())
    support = endorsed is not None and all(x["experience"] for x in blocks.values())
    report = dict(schema="tre-s3-report/1", source="synthetic", scope="one assembly, previously unseen actions",
                  protocol=cfg.get("protocol","moment-v1"),
                  counts=summary(rows), dual_choice=lock["dual_choice"], experience_choice=lock["experience_choice"],
                  selected=chosen["id"], scale=normal, blocks=blocks, dual_passed=dual_ok,
                  experience_supported=support, blind_run=True, evidence_verified=True,
                  control_checks=controls["checks"], prediction=sha(dest/"prediction.json"),
                  detail=sha(private/"scores.json"))
    save(dest/"report.json",report)
    print("dual",dual_ok,"hold and pair support",support,flush=True)
    return 0 if dual_ok and support else 1
