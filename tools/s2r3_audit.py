"""S2-r3 audit. Verify the sealed inputs, development choice and paired R2/R3 evidence."""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tre_config import param

from benchmark.l3_gates import STRONG, WEAK
from benchmark.l3_metrics import COL
from benchmark.provenance import read, verified, bind, digest, require
from benchmark.run_m0prime import EPISODES, HELDOUT_MATERIALS, REPORT as R2_REPORT
from tools.s2_score import version as legacy_version
from tools.s2r3_models import FEATURES
from tools.s2r3_score import OUT, REPORT, ROOT, selection_for, version


def validate_choice(choice, spec):
    train = sorted(k for k, _ in spec["order"] if k.split("__")[0] not in HELDOUT_MATERIALS)
    strokes = [k for k in train if "__ballstroke_" in k]
    groups = sorted({k.split("__")[0] for k in strokes})
    folds = choice["folds"]
    require(choice["training_episodes"] == len(train) == param("matrix.split_sizes")["heldout_material"][0] and choice["strokes"] == strokes
            and len(strokes) == param("matrix.training_strokes") and len(groups) == param("matrix.training_groups"), "unexpected development samples")
    require(choice["ridge"] == param("model.ridge") and choice["energy"] == param("model.marker_energy"), "development rule changed")
    require([f["excluded"] for f in folds] == groups, "missing development fold")
    n = sum(f["n_val"] for f in folds)
    require(all(f["n_train"] + f["n_val"] == n and f["n_val"] > 0 for f in folds), "fold sizes")
    pooled = choice["pooled_px"]
    for k in ("analytic", *FEATURES):
        rms = math.sqrt(sum(f["n_val"] * f["rmse_px"][k]**2 for f in folds) / n)
        require(math.isclose(rms, pooled[k], rel_tol=1e-12), "inconsistent cross-validation error")
    require(choice["selected"] == min(FEATURES, key=pooled.get), "development choice disagrees with folds")


def frame_counts(spec):
    """Independent contact, release and finite-label counts on the existing test records."""
    valid = invisible = total = 0
    for key, _ in spec["order"]:
        if key.split("__")[0] not in HELDOUT_MATERIALS:
            continue
        with np.load(EPISODES / key / "arrays.npz", allow_pickle=False) as arrays:
            b = arrays["b"]
            finite = np.isfinite(arrays["out_force_contact_n"][:, 0])
        contact = b[:, COL["contact_present"]].astype(bool)
        release = contact & b[:, COL["normal_state_releasing"]].astype(bool)
        total += int((contact & finite).sum())
        valid += int((release & finite).sum())
        invisible += int((release & ~finite).sum())
    return valid, invisible, total


def validate_g9(r, old, counts):
    g9 = r["g9"]
    frames = g9["frames"]
    require(g9["carrier"] == "synthetic_oracle_v3" and g9["factor"] == param("validation.release_factor"), "wrong G9 intervention")
    require((frames["releasing"], frames["nominal_invisible"], frames["pooled"]) == counts
            and 0 < frames["changed"] <= frames["releasing"] < frames["pooled"], "G9 frame mismatch")
    oracle = r["results"][g9["carrier"]]
    for name in ("analytic", "unmodified", "injected"):
        item = g9[name]
        u = item["release_rmse_n"] / oracle["fn_releasing_rmse_n"]
        a = item["all_rmse_n"] / oracle["fn_all_rmse_n"]
        require(item["unload_vs_all"] == [u, a] and item["passed"] == (u >= param("validation.unload_ratio") and u > a),
                "wrong G9 ratios or predicate")
    require(g9["unmodified"]["unload_vs_all"] == [1.0, 1.0] and not g9["unmodified"]["passed"],
            "unmodified control changed")
    for key, rep in (("analytic", old), ("injected", r)):
        pair = g9[key]["unload_vs_all"]
        require(rep["wiring"]["unload_to_oracle_ratio"] == pair[0]
                and rep["wiring"]["unload_vs_all"] == pair
                and rep["gates"]["L3-G9_unload_visible"] == g9[key]["passed"], "G9 report mismatch")


def validate_pair(r, old):
    for k in ("zero_v1", "analytic_ab_v1", "synthetic_oracle_v3"):
        require(r["results"][k] == old["results"][k], "reference drift")
    candidate = r["results"]["residual_ab_r3"]
    require(all(candidate[k] == v for k, v in old["results"]["residual_ab_v1"].items()
                if k.startswith("fn_")), "Fn branch changed")
    require(all(r["wiring"][k] == v for k, v in old["wiring"].items() if not k.startswith("unload")),
            "wiring drift")
    mk, prev = r["marker"], old["marker"]
    require(mk["basis"] == prev["basis"] and mk["thresholds_px"] == prev["thresholds_px"],
            "marker protocol changed")
    require(all(mk["stroke"][k] == prev["stroke"][k] for k in ("constant_coef", "zero_coef", "baseline"))
            and mk["press"]["candidate"] == mk["press"]["baseline"] == prev["press"]["baseline"],
            "marker controls changed")


def finish():
    fp = verified(EPISODES)
    spec = read(ROOT / "matrix.json")["spec"]
    rev = version()
    choice = selection_for(rev)
    require(choice["matrix_sha256"] == fp["sha256"], "stale selection matrix")
    validate_choice(choice, spec)
    pre = read(OUT.parent / "s2/preflight.json")
    m0 = read(OUT.parent / "m0/report.json")
    require(pre["matrix"] == fp and pre["method"] == fp["method"] and pre["variant"] == fp["variant"],
            "stale preflight")
    g = bind(read(ROOT / "g6_report.json"), fp)
    old = bind(read(R2_REPORT), fp)
    r = bind(read(REPORT), fp)
    require(old["scorer"] == "S2-r2" and old["scoring_files"] == legacy_version()
            and old["revision"] == digest([fp, legacy_version()]), "stale R2 scorer")
    require(r["scorer"] == "S2-r3" and r["scoring_files"] == rev
            and r["selection_digest"] == choice["digest"] and r["feature"] == choice["selected"]
            and r["revision"] == digest([fp, rev, choice["digest"]]), "stale R3 scorer or selection")
    require(max(r["body_error_max_n"].values()) < 1e-9, "inconsistent predicted forces")
    require(r["g6_digest"] == old["g6_digest"] == g["result_digest"]
            and r["g6_dataset_fingerprint"] == {"report": fp, "now": fp, "fresh": True}, "stale G6")
    validate_pair(r, old)
    validate_g9(r, old, frame_counts(spec))
    mk = r["marker"]
    stroke, press, basis = mk["stroke"], mk["press"], mk["basis"]
    invalid = sorted(k for k, a in pre["final"].items() if not a["valid"])
    slots = g["g6"]["single"]
    w = r["wiring"]
    tests = dict(
        m0=pre["m0"] == m0["m0_gates"] and len(pre["m0"]) == 5 and all(pre["m0"].values()) and m0["m0_passed"],
        complete_matrix=r["episodes"] == param("matrix.episodes") and r["splits"] == param("matrix.split_sizes"),
        strong=all(slots[k]["ratio_sigma"] >= param("validation.g6_sigma_mult") and slots[k]["status"] == "pass" for k in STRONG),
        weak=all(slots[k]["status"] == "report_only" for k in WEAK),
        single_faults=all(g["sabotage_single"][k][0] < param("validation.single_fault") and g["sabotage_single"][k][1] == "fail"
                          for k in STRONG),
        joint_fault=g["collinear_tau_joint"]["min_singular"] <= param("validation.joint_fault") * g["g6"]["joint"]["min_singular"],
        drop_B=w["ignore_b_ratio"] < param("validation.ignore_contact") and w["ignore_b_fails"] and w["b_shuffle_ratio"] >= param("validation.shuffle_contact"),
        drop_memory=w["ignore_memory_a_ratio"] < param("validation.ignore_memory") and w["a_memory_shuffle_ratio"] >= param("validation.shuffle_memory"),
        wire=r["g5_wire_check"]["detected"],
        g9=r["g9"]["injected"]["passed"] and not r["g9"]["unmodified"]["passed"],
        g11=stroke["candidate"] <= param("validation.stroke_px") and stroke["constant_coef"] > param("validation.stroke_px")
            and stroke["zero_coef"] >= param("validation.restore_ratio") * stroke["baseline"],
        g12=press["candidate"] <= param("validation.press_px") < press["stroke_on_press"],
        rank=basis["k"] == basis["k_energy_rule"] and basis["rule_energy"] == param("model.marker_energy") <= basis["energy"] <= 1
             and basis["train_action"] == "stroke" and basis["train_episodes"] == param("matrix.training_strokes"),
        marker_faults=len(mk["must_fail"]) == 3 and all(mk["must_fail"].values()),
        all_gates=r["passed"] == r["of"] == len(r["gates"]) == 12 and all(r["gates"].values()) and r["all_passed"],
        motion=[pre["motions"][k]["records"] for k in ("press", "stroke")] == param("matrix.record_counts")
               and all(m["valid"] == m["records"] == m["axis_negatives"] and m["truncated"] == 0
                       and m["valid_rate"] == 1.0 for m in pre["motions"].values()),
        geometry=len(pre["final"]) == param("matrix.geometry_runs") and all(not a["failed"] and a["p95_ms"] <= param("validation.geometry_budget_ms") and a["replay"]
                                                  for a in pre["final"].values()))
    summary = dict(checks=tests, evidence=r["evidence_class"], gates=r["gates"], wiring=w, marker=mk,
                   scorer=r["scorer"], revision=r["revision"], body_error_max_n=r["body_error_max_n"],
                   feature=r["feature"], selection_digest=r["selection_digest"], g9=r["g9"],
                   results=r["results"], splits=r["splits"], dataset=fp, seconds=r["seconds"],
                   nominal_valid=not invalid, invalid_boundary_cases=invalid, applicable_passed=all(tests.values()),
                   strong_min_sigma=min(slots[k]["ratio_sigma"] for k in STRONG),
                   audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   scores_digest=digest({k: v for k, v in r.items() if k not in ("result_digest", "seconds")}))
    (OUT / "score.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("failed review checks", [k for k, v in tests.items() if not v])
    print("failed gates", [k for k, v in r["gates"].items() if not v])
    print("invalid boundary cases", invalid)
    return all(tests.values())


if __name__ == "__main__":
    raise SystemExit(0 if finish() else 1)
