"""Score the selected model on its bound dataset. Report both clean and analytic intervention controls."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from tre_config import param

from benchmark.run_m0prime import (ROOT, EPISODES, SIGMA_F, SIGMA_PX, load_episodes,
    splits, evaluate, wire_break_check, marker_pooled, _seg_rmse)
from benchmark import l3_metrics as M
from benchmark.ablation import shuffle_B, shuffle_memory
from benchmark.provenance import verified, read, bind, require, digest
from episode_contract import contact_b, finger_probe, material_a, tactile_out
from forward_models.l3_models import IgnoreB, SynthOracle3, ZeroModel3
from tools.s2_models import (AnalyticR2 as AnalyticABBaseline, NoMemoryR2 as IgnoreMemoryA,
    UnloadR2 as UnloadScaled)
from tools.s2_direction import body_check

from tools.s2_score import marker_variant
from tools.s2r3_models import FEATURES, ResidualR3, fixed_optics, inject_release, release_mask


OUT = ROOT.parent / "s2-r3"
REPORT = OUT / "m0prime_report.json"
DEVELOPMENT = OUT / "development.json"


def version():
    return {p: hashlib.sha256((PROJECT / "tools" / p).read_bytes()).hexdigest()
            for p in ("s2_score.py", "s2_direction.py", "s2_models.py",
                      "s2r3_models.py", "s2r3_dev.py", "s2r3_score.py")}


def selection_for(revision):
    choice = read(DEVELOPMENT)
    require(choice["digest"] == digest({k: v for k, v in choice.items() if k != "digest"}),
            "development choice changed")
    require(choice["files"] == {k: revision[k] for k in ("s2r3_models.py", "s2r3_dev.py")},
            "development feature implementation changed")
    require(choice["selected"] in FEATURES, "unknown feature")
    return choice


def intervention(test, clean_preds, legacy_preds, baseline, peak):
    injected = []
    visible = invisible = changed = total = 0
    for e, clean, legacy in zip(test, clean_preds, legacy_preds, strict=True):
        q = e.query()
        frames = baseline._record(q)[0]
        release = M.state_mask(e, "releasing")
        use = release_mask(q, clean)
        require(np.array_equal(use, release & np.isfinite(clean.fn))
                and np.array_equal(use, release_mask(q, legacy))
                and np.array_equal(use, release & np.isfinite(e.out.fn)), "different G9 release masks")
        expected = clean.force_contact_n.copy()
        expected[use, 0] *= param("validation.release_factor")
        pred = inject_release(q, clean, frames)
        require(np.array_equal(pred.force_contact_n, expected, equal_nan=True)
                and np.array_equal(pred.force_body_n[~use], clean.force_body_n[~use], equal_nan=True)
                and pred.marker_disp_px is clean.marker_disp_px
                and pred.marker_disp_surface_m is clean.marker_disp_surface_m, "G9 intervention leaked")
        visible += int(use.sum())
        invisible += int((release & ~use).sum())
        changed += int((pred.fn[use] != clean.fn[use]).sum())
        total += int(np.isfinite(M.fn_error(e, clean)).sum())
        injected.append(pred)
    require(changed > 0 and total > visible, "empty G9 intervention or control")
    peak["oracle_release_scaled"] = max(body_check(e.query(), p, baseline._record(e.query())[0])
                                        for e, p in zip(test, injected))
    require(peak["oracle_release_scaled"] < 1e-9, "G9 reference body/contact disagreement")
    return M.pooled(test, injected), dict(releasing=visible, nominal_invisible=invisible,
                                          changed=changed, pooled=total)


def compare_g9(metrics, oracle):
    release = metrics["fn_releasing_rmse_n"] / oracle["fn_releasing_rmse_n"]
    mixed = metrics["fn_all_rmse_n"] / oracle["fn_all_rmse_n"]
    return dict(release_rmse_n=metrics["fn_releasing_rmse_n"], all_rmse_n=metrics["fn_all_rmse_n"],
                unload_vs_all=[release, mixed], passed=bool(release >= param("validation.unload_ratio") and release > mixed))


@fixed_optics()
def run(write=True):
    revision = version()
    selection = selection_for(revision)
    t0 = time.perf_counter()
    fp_now = verified(EPISODES)
    require(selection["matrix_sha256"] == fp_now["sha256"], "selection belongs to a different matrix")
    g6_file = ROOT / "g6_report.json"
    g6_all = bind(read(g6_file), fp_now)
    eps = load_episodes()
    sp = splits(eps)
    train, test = sp["heldout_material"]
    results = {}
    base_mk, cand = AnalyticABBaseline(), ResidualR3(feature=selection['selected'])
    peak = {}
    for m in (ZeroModel3(), base_mk, cand, SynthOracle3()):
        m.fit(train)
        res, preds = evaluate(m, test)
        if isinstance(m, SynthOracle3):
            clean_preds = preds
        if m is cand or m is base_mk:
            peak[m.model_id] = max(body_check(e.query(),p,base_mk._record(e.query())[0])
                                   for e,p in zip(test,preds))
            require(peak[m.model_id] < 1e-9, "predicted forces disagree across frames")
        print("evaluated", m.model_id, flush=True)
        results[m.model_id] = {"role": m.role, **res}
    print(f"loaded {len(eps)} episodes, evaluated {len(test)} test / {len(train)} train "
          f"({time.perf_counter() - t0:.0f} s)")
    for mid, r in results.items():
        print(f"  {mid:32s} fn_all {r['fn_all_rmse_n']:.4f} N  marker {r['marker_rmse_px']:.4f} px")

    orc, zero = results["synthetic_oracle_v3"], results["zero_v1"]
    gates = {
        "L3-G1_oracle_at_noise_floor": bool(orc["fn_all_rmse_n"] <= param("validation.noise_margin") * SIGMA_F
                                            and orc["marker_rmse_px"] <= param("validation.noise_margin") * SIGMA_PX),
        "L3-G2_zero_is_worst": all(
            r["fn_all_rmse_n"] < zero["fn_all_rmse_n"] and r["marker_rmse_px"] < zero["marker_rmse_px"]
            for mid, r in results.items() if r["role"] != "reference"),
    }
    tr_m, te_m = sp["heldout_material"]
    tr_r, te_r = sp["heldout_rate"]
    tr_d, te_d = sp["heldout_depth"]
    gates["L3-G3_splits_disjoint"] = (
        not {e.a.material_id for e in tr_m} & {e.a.material_id for e in te_m}
        and not {e.tags["kinematics"] for e in tr_r} & {e.tags["kinematics"] for e in te_r}
        and not {e.tags["kinematics"] for e in tr_d} & {e.tags["kinematics"] for e in te_d})
    gates["L3-G4_labelled_synthetic"] = all(e.source == "synthetic" for e in eps)
    wire = wire_break_check(eps)
    gates["L3-G5_wire_broken_detected"] = bool(wire["detected"])
    g6 = g6_all["g6"] if g6_all else None
    fp_g6 = g6_all.get("dataset") if g6_all else None
    g6_fresh = bool(fp_g6 == fp_now)
    gates["L3-G6_a_sensitive"] = bool(g6 and g6["status"] == "pass" and g6_fresh)

    rng = np.random.default_rng(param("validation.seed"))
    base_res = results[cand.model_id]
    shuffled = shuffle_B(test, rng)
    res_b = M.pooled(test, [cand.predict(q) for q in shuffled])
    ratio_b = res_b["fn_all_rmse_n"] / base_res["fn_all_rmse_n"]
    ign = IgnoreB()
    ign.fit(train)
    base_ig, _ = evaluate(ign, test)
    res_ig = M.pooled(test, [ign.predict(q) for q in shuffled])
    ratio_ig = res_ig["fn_all_rmse_n"] / base_ig["fn_all_rmse_n"]
    gates["L3-G7_b_carries_information"] = bool(ratio_b >= param("validation.shuffle_contact"))
    wires = {"b_shuffle_ratio": ratio_b, "ignore_b_ratio": ratio_ig, "ignore_b_fails": bool(ratio_ig < param("validation.ignore_contact"))}

    nonrigid = [e for e in test if not e.a.get("rigid")]
    mem_q = shuffle_memory(nonrigid, rng)
    cand2 = cand
    base_nr = _seg_rmse(cand2, [e.query() for e in nonrigid], nonrigid, ("holding", "releasing"))
    shuf_nr = _seg_rmse(cand2, mem_q, nonrigid, ("holding", "releasing"))
    ratio_a = shuf_nr / base_nr if base_nr else float("inf")
    ign_m = IgnoreMemoryA()
    ign_m.fit(train)
    base_im = _seg_rmse(ign_m, [e.query() for e in nonrigid], nonrigid, ("holding", "releasing"))
    shuf_im = _seg_rmse(ign_m, mem_q, nonrigid, ("holding", "releasing"))
    ratio_im = shuf_im / base_im if base_im else float("inf")
    gates["L3-G8_memory_in_a"] = bool(ratio_a >= param("validation.shuffle_memory"))

    sab = UnloadScaled()
    sab.fit(train)
    legacy, bad_preds = evaluate(sab, test)
    peak[sab.model_id] = max(body_check(e.query(), p, base_mk._record(e.query())[0])
                             for e,p in zip(test,bad_preds))
    require(peak[sab.model_id] < 1e-9, "G9 body/contact disagreement")
    res_sab, counts = intervention(test, clean_preds, bad_preds, base_mk, peak)
    clean = M.pooled(test, clean_preds)
    require(all(v == orc[k] for k, v in clean.items()), "mutated clean predictions")
    g9 = dict(carrier=SynthOracle3.model_id, factor=param("validation.release_factor"), frames=counts,
              analytic=compare_g9(legacy, orc), injected=compare_g9(res_sab, orc),
              unmodified=compare_g9(clean, orc))
    require(not g9["unmodified"]["passed"], "unmodified oracle passes fault gate")
    print("G9 controls", g9, flush=True)
    unload_ratio = (res_sab["fn_releasing_rmse_n"] / orc["fn_releasing_rmse_n"]
                    if orc["fn_releasing_rmse_n"] else float("inf"))
    all_ratio = res_sab["fn_all_rmse_n"] / orc["fn_all_rmse_n"]
    gates["L3-G9_unload_visible"] = bool(unload_ratio >= param("validation.unload_ratio") and unload_ratio > all_ratio)
    gates["L3-G10_contracts_frozen"] = (
        material_a.compute_schema_hash() == material_a.SCHEMA_HASH
        and contact_b.compute_schema_hash() == contact_b.SCHEMA_HASH
        and tactile_out.compute_schema_hash() == tactile_out.SCHEMA_HASH
        and finger_probe.compute_schema_hash() == finger_probe.SCHEMA_HASH)

    # ---- Marker low-rank residual, L3-G11 / L3-G12 ----------------------------
    G11_PX, G12_PX = param("validation.stroke_px"), param("validation.press_px")
    press_te = [e for e in test if e.action_type == "press"]
    stroke_te = [e for e in test if e.action_type == "stroke"]
    cand_mk = cand
    marker = {
        "basis": {"rule_energy": cand_mk.marker_energy, "energy": cand_mk.marker_energy_used,
                  "k": cand_mk.marker_k, "k_energy_rule": getattr(cand_mk, "marker_k_rule", None),
                  "train_episodes": sum(1 for e in train if e.action_type == "stroke"),
                  "train_action": "stroke"},
        "press": {"baseline": marker_pooled(base_mk, press_te),
                  "candidate": marker_pooled(cand_mk, press_te)},
        "stroke": {"baseline": marker_pooled(base_mk, stroke_te),
                   "candidate": marker_pooled(cand_mk, stroke_te)},
        "thresholds_px": {"L3-G11_stroke": G11_PX, "L3-G12_press": G12_PX},
    }
    marker["stroke"]["zero_coef"] = marker_pooled(
        marker_variant(cand_mk, w_marker=None, marker_use_constant=False), stroke_te)
    marker["stroke"]["constant_coef"] = marker_pooled(
        marker_variant(cand_mk, w_marker=None, marker_use_constant=True), stroke_te)
    marker["press"]["stroke_on_press"] = marker_pooled(
        marker_variant(cand_mk, marker_on_any_action=True), press_te)
    g11_ok = bool(marker["stroke"]["candidate"] is not None and marker["stroke"]["candidate"] <= G11_PX)
    g11_must_fail = bool(marker["stroke"]["zero_coef"] is not None
                         and marker["stroke"]["zero_coef"] >= param("validation.restore_ratio") * marker["stroke"]["baseline"]
                         and marker["stroke"]["constant_coef"] > G11_PX)
    g12_ok = bool(marker["press"]["candidate"] is not None and marker["press"]["candidate"] <= G12_PX)
    g12_must_fail = bool(marker["press"]["stroke_on_press"] > G12_PX)
    marker["must_fail"] = {"zero_coef_returns_to_baseline": g11_must_fail and
                           marker["stroke"]["zero_coef"] >= param("validation.restore_ratio") * marker["stroke"]["baseline"],
                           "constant_coef_misses_g11": marker["stroke"]["constant_coef"] > G11_PX,
                           "stroke_on_press_breaks_g12": g12_must_fail}
    gates["L3-G11_stroke_marker_gain"] = bool(g11_ok and g11_must_fail)
    gates["L3-G12_press_not_degraded"] = bool(g12_ok and g12_must_fail)
    print(f"marker px  stroke base {marker['stroke']['baseline']:.4f} -> cand "
          f"{marker['stroke']['candidate']:.4f} (zero {marker['stroke']['zero_coef']:.4f}, "
          f"const {marker['stroke']['constant_coef']:.4f})  k={marker['basis']['k']}")
    print(f"marker px  press  base {marker['press']['baseline']:.4f} -> cand "
          f"{marker['press']['candidate']:.4f} (stroke-on-press {marker['press']['stroke_on_press']:.4f})")
    report = {"schema": "tre-m0prime-report/v1", "evidence_class": "pipeline_check_only",
              "episodes": len(eps), "splits": {k: [len(a), len(b)] for k, (a, b) in sp.items()},
              "results": results,
              "wiring": {**wires, "a_memory_shuffle_ratio": ratio_a, "ignore_memory_a_ratio": ratio_im,
                         "unload_to_oracle_ratio": unload_ratio, "unload_vs_all": [unload_ratio, all_ratio]},
              "g6_source": g6_file.name, "g6_digest": g6_all["result_digest"], "dataset": fp_now,
              "g6_dataset_fingerprint": {"report": fp_g6, "now": fp_now, "fresh": g6_fresh},
              "g5_wire_check": wire, "gates": gates, "marker": marker,
              "limitations": {
                  "marker_prediction": "analytic baseline + fitted low-rank marker residual on stroke "
                                       "frames. Press carries no correction: it is already at the "
                                       "noise floor and the branch is action-gated",
                  "marker_scope": "Synthetic training-material selection. Previously evaluated holdout. "
                                  "No assertion of physical sensor accuracy.",
                  "marker_surface_jacobian": "the pixel correction is mapped to marker_disp_surface_m with "
                                             "the camera Jacobian at each marker's reference position; "
                                             "large shifts may need a per-frame Jacobian",
                  "marker_rmse_px_pooled_all_actions": {k: v["marker_rmse_px"] for k, v in results.items()},
                  "marker_rmse_px_pooled_all_actions_note": "pooled over press and stroke; do NOT cite in "
                                                            "conclusions (it reads as a global gain). Cite "
                                                            "marker_rmse_px per action only",
                  "marker_rmse_px": {a: {k: marker[a][k] for k in ("baseline", "candidate")}
                                     for a in ("press", "stroke")},
                  "marker_rmse_px_is_never_pooled_across_actions": True,
                  "marker_noise_floor_px": SIGMA_PX,
                  "evaluation_scope": "Offline synthetic benchmark only."},
              "passed": sum(gates.values()), "of": len(gates), "all_passed": all(gates.values()),
              "seconds": round(time.perf_counter() - t0, 1)}
    report.update(scorer="S2-r3", scoring_files=revision, g9=g9,
                  feature=selection["selected"], selection_digest=selection["digest"],
                  revision=digest([fp_now, revision, selection["digest"]]),
                  body_error_max_n=peak, evidence_class="pipeline_check_only")
    if write:
        require(revision == version() and selection_for(revision) == selection, "scorer changed during run")
        json.dumps(report, allow_nan=False)
        require(verified(EPISODES) == fp_now and read(g6_file) == g6_all, "inputs changed during M0 prime")
        report["result_digest"] = digest(report)
        with REPORT.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    print("M0' gates:")
    for k, v in gates.items():
        print(f"  {k:36s} {v}")
    print("wiring:", json.dumps(report["wiring"], default=float))
    print(f"m0prime_passed = {report['all_passed']}  ({report['passed']}/{report['of']})  -> {REPORT}")
    return report


if __name__ == "__main__":
    raise SystemExit(0 if run()["all_passed"] else 1)
