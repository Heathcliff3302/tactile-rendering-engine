"""S2 independent review of one run. Run with the interpreter in the corresponding snapshot."""
from pathlib import Path
import argparse
import json
import math
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tre_config import param
from benchmark.provenance import read, bind, verified, digest, require, arrays_hash, method
from contact_field.replay import check_consistency, load_record, load_world
from episode_contract.frames import TIMING_ARRAYS
from world.variant import active_variant
from world.scenarios import classic_matrix, ball_matrix

EXP = ROOT / "experiments"
BASE = EXP / "layer3"
OUT = EXP / "s2"


def arrays(d):
    return digest([arrays_hash(d / "world.npz"), arrays_hash(d / "contact_field.npz", TIMING_ARRAYS)])


def check_direction(body, contact, normal, rotation):
    # World forces reconstructed independently from the body and the surface normal.
    finite = np.isfinite(contact)
    require(finite.any() and (~finite).any(), "missing contact or free-space anchor")
    require(np.all(body[~finite] == 0), "nonzero force in free space")
    axial = np.einsum("ti,tij,tj->t", normal[finite], rotation[finite], body[finite])
    require(np.allclose(axial, contact[finite], rtol=1e-9, atol=1e-10), "wrong force axes")
    require(np.max(contact[finite]) > 0, "no positive contact force")


def load_geometry(d, spec):
    r = load_record(d)
    w = read(d / "world.json")
    require(w["fingertip_variant"] == r.metadata["fingertip_variant"] == spec["variant"], "wrong profile")
    require(check_consistency(r, load_world(d))["consistent"], "inconsistent playback")
    a = r.metadata["acceptance"]
    q = r.metadata["acceptance_quantities"]
    p95 = float(np.percentile(r.tables["frames"]["compute_ms"], 95))
    require(abs(q["gates"]["g33_compute_within_budget"]["p95_ms"] - p95) < 1e-9, "timing mismatch")
    return dict(array_digest=arrays(d), valid=w["valid"], bottom=w["gel_bottom_out"],
                clearance_mm=1000*w["rigid_min_clearance_m"], inner_mm=1000*w["inner_shell_min_clearance_m"],
                replay=True, p95_ms=p95, gates=[a["passed"],a["applicable"],q["passed"],q["applicable"]],
                failed=[k for g in (a,q) for k,v in g["gates"].items() if v["status"] == "fail"],
                truncated=int(r.touches_view_edge.sum()), contact=int((r.n_contact>0).sum()))


def geometry(spec):
    rows = {}
    for part, scenarios in [("matrix",classic_matrix()), ("ball",ball_matrix())]:
        parent = EXP / "world" / part
        require(set(p.name for p in parent.iterdir()) == {s.name for s in scenarios}, "scene inventory")
        for s in scenarios:
            p = parent / s.name
            require(read(p / "world.json")["scenario"] == json.loads(json.dumps(s.to_dict())), "scene mismatch")
            rows[s.name] = load_geometry(p, spec)
    return rows


def retime():
    """Repeat only the failed timing cases. Never replace initial evidence."""
    from contact_field.run import default_grid, run_scenario
    from contact_field.acceptance_quantities import evaluate_quantities
    from contact_field.acceptance import evaluate
    from contact_field.acceptance_sphere import evaluate_sphere
    from contact_field.objects import HalfSpace, Sphere
    from world.trajectory import PHASES

    grid = default_grid(param("geometry.grid.binning"))
    dest = OUT / ("retest-" + str(time.time_ns()))
    dest.mkdir()
    spec = read(BASE / "inputs.json")
    for part, scenarios in [("matrix",classic_matrix()), ("ball",ball_matrix())]:
        for s in scenarios:
            original = EXP / "world" / part / s.name
            acc = read(original / "contact_field.json")
            if not any(v["status"]=="fail" and "compute_within_budget" in k
                       for group in ("acceptance","acceptance_quantities")
                       for k,v in acc[group]["gates"].items()):
                continue
            world, w, f = run_scenario(s, grid)
            obj = HalfSpace() if part == "matrix" else Sphere.from_ball(s.ball)
            f.metadata["acceptance"] = (evaluate if part == "matrix" else evaluate_sphere)(world,w,f)
            f.metadata["acceptance_quantities"] = evaluate_quantities(world,w,f,f.tables,obj,PHASES)
            d = dest / s.name
            w.save(d)
            f.save(d)
            row = load_geometry(d, spec)
            require(arrays(original)==row["array_digest"], "different arrays on retest")
            print(s.name, round(row["p95_ms"],4), row["failed"],flush=True)


def check_motion():
    from scipy.spatial.transform import Rotation
    seen = set()
    sample = None
    status = {}
    for rec in sorted((BASE / "records").iterdir()):
        meta = read(rec/"world.json")
        kind = "stroke" if meta["scenario"].get("program_type") == "ball_stroke" else "press"
        row = status.setdefault(kind,dict(records=0,valid=0,truncated=0,contact=0,frames=0,
                                           valid_points=0,point_frames=0,min_rigid_mm=math.inf,
                                           min_inner_mm=math.inf,axis_negatives=0, latency=[]))
        with np.load(rec/"contact_field.npz") as z:
            mask = z["n_contact"]>0
            require(int(mask.sum()) >= param("motion.min_coulomb_frames"), "insufficient contact")
            row["contact"] += int(mask.sum())
            row["truncated"] += int(z["touches_view_edge"][mask].sum())
            row["latency"].extend(z["f_compute_ms"].tolist())
            row["frames"] += len(mask)
            normals = np.column_stack([z["f_normal_contact_"+a] for a in "xyz"])
        row["records"] += 1
        row["valid"] += int(meta["valid"] and not meta["gel_bottom_out"])
        for key, label in [("rigid_min_clearance_m","min_rigid_mm"), ("inner_shell_min_clearance_m","min_inner_mm")]:
            row[label] = min(row[label],1000*meta[key])
        for p in sorted((BASE/"episodes").glob("*__"+rec.name)):
            require(p.name not in seen, "duplicate episode")
            seen.add(p.name)
            with np.load(p / "arrays.npz") as z:
                q = z["pose_body"][:,3:]
                R = Rotation.from_quat(q, scalar_first=True).as_matrix()
                body = z["out_force_body_n"]
                fn = z["out_force_contact_n"][:,0]
                require(np.array_equal(mask,np.isfinite(fn)), "contact mask")
                check_direction(body,fn,normals,R)
                if sample != rec.name:
                    try:
                        check_direction(-body,fn,normals,R)
                    except ValueError as exc:
                        require("axes" in str(exc),"wrong failure")
                        row["axis_negatives"] += 1
                    else:
                        raise ValueError("axis reversal not rejected")
                    sample = rec.name
                valid = z["out_marker_valid"][mask]
                row["valid_points"] += int(valid.sum())
                row["point_frames"] += valid.size
    require(len(seen)==param("matrix.episodes") and (status["press"]["records"],status["stroke"]["records"])==tuple(param("matrix.record_counts")),
            "missing motion")
    for row in status.values():
        row["p95_ms"] = float(np.percentile(row.pop("latency"),95))
        row["valid_rate"] = row["valid_points"]/row["point_frames"]
        row["truncated_rate"] = row["truncated"]/row["contact"]
    return status


def verify_pre():
    spec = read(BASE/"inputs.json")
    require(spec["method"] == method() and spec["variant"] == active_variant().ref(), "wrong method or profile")
    require(digest(spec)==digest(read(BASE/"matrix.json")["spec"]), "stale input file")
    cases = geometry(spec)
    attempts = {}
    for directory in sorted(OUT.glob("retest-*")):
        for d in directory.iterdir():
            row = load_geometry(d,spec)
            require(row["array_digest"]==cases[d.name]["array_digest"],"retest mismatch")
            attempts.setdefault(d.name,[]).append(row)
    final = {k:attempts.get(k,[r])[-1] for k,r in cases.items()}
    m0 = read(EXP/"m0/report.json")
    require(len(m0["m0_gates"])==5 and all(m0["m0_gates"].values()) and m0["m0_passed"],"M0 failed")
    metrics = check_motion()
    data = dict(method=spec["method"], variant=spec["variant"], initial=cases, attempts=attempts, final=final,
                m0=m0["m0_gates"], matrix=read(BASE/"matrix.json")["fingerprint"], motions=metrics)
    (OUT/"preflight.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print("M0 5/5. Failed gates",[(k,v["failed"]) for k,v in final.items() if v["failed"]])
    print("invalid geometry", [k for k,v in final.items() if not v["valid"]])
    print("motion checks",metrics)

def finish():
    from benchmark.l3_gates import STRONG, WEAK
    from tools.s2_score import version
    fp = verified(BASE/"episodes")
    pre = read(OUT/"preflight.json")
    require(fp == pre["matrix"],"stale geometry report")
    g = bind(read(BASE/"g6_report.json"),fp)
    r = bind(read(BASE/"m0prime_report.json"),fp)
    require(r.get("scorer") == "S2-r2" and r.get("scoring_files") == version()
            and r["revision"] == digest([fp,version()]), "stale scoring implementation")
    require(max(r["body_error_max_n"].values()) < 1e-9, "inconsistent predicted forces")
    require(r["g6_digest"] == g["result_digest"] and r["g6_dataset_fingerprint"]["fresh"],"stale G6")
    try:
        bind(g, {**fp, "sha256":"0"*64})
    except ValueError as exc:
        require("stale" in str(exc),"unexpected stale failure")
    else:
        raise ValueError("old G6 accepted")
    slots = g["g6"]["single"]
    w = r["wiring"]
    tests = dict(
        complete_matrix=r["episodes"] == param("matrix.episodes") and r["splits"] == param("matrix.split_sizes"),
        strong=all(slots[k]["ratio_sigma"]>=param("validation.g6_sigma_mult") and slots[k]["status"]=="pass" for k in STRONG),
        weak=all(slots[k]["status"]=="report_only" for k in WEAK),
        single_faults=all(g["sabotage_single"][k][0]<param("validation.single_fault") and g["sabotage_single"][k][1]=="fail" for k in STRONG),
        joint_fault=g["collinear_tau_joint"]["min_singular"]<=param("validation.joint_fault")*g["g6"]["joint"]["min_singular"],
        drop_B=w["ignore_b_ratio"]<param("validation.ignore_contact") and w["ignore_b_fails"],
        drop_memory=w["ignore_memory_a_ratio"]<param("validation.ignore_memory"),
        wire=r["g5_wire_check"]["detected"],
        marker_faults=all(r["marker"]["must_fail"].values()),
        all_gates=len(r["gates"])==12 and all(r["gates"].values()) and r["all_passed"],
        motion=all(m["valid"]==m["records"] and m["truncated"]==0 and m["axis_negatives"]==m["records"]
                   for m in pre["motions"].values()),
        geometry=all(not a["failed"] and a["p95_ms"] <= param("validation.geometry_budget_ms") and a["replay"] for a in pre["final"].values()),
        nominal_valid=all(a["valid"] for a in pre["final"].values()))
    summary = dict(checks=tests, evidence=r["evidence_class"], gates=r["gates"], wiring=w, marker=r["marker"],
                   scorer=r["scorer"], revision=r["revision"], body_error_max_n=r["body_error_max_n"],
                   results=r["results"], splits=r["splits"], dataset=fp, seconds=r["seconds"],
                   strong_min_sigma=min(slots[k]["ratio_sigma"] for k in STRONG),
                   scores_digest=digest({k:v for k,v in r.items() if k not in ("result_digest","seconds")}))
    (OUT/"score.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print("failed review checks", [k for k,v in tests.items() if not v])
    print("failed gates", [k for k,v in r["gates"].items() if not v])
    return all(tests.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["geometry", "retime", "pre", "score"])
    action = ap.parse_args().action
    if action=="geometry":
        print([(k,round(v["p95_ms"],3)) for k,v in geometry(read(BASE/"inputs.json")).items()])
    elif action=="retime":
        retime()
    elif action=="pre":
        verify_pre()
    else:
        raise SystemExit(0 if finish() else 1)
