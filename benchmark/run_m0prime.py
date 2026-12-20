"""M0': the layer 3 convergence run.

    python -m benchmark.run_m0prime

Order: the layer 3 dataset (built by ``python -m synth.layer3_gen --matrix``: camera-clock layer 1/2
records -> episodes) -> splits -> models -> the twelve gates L3-G1..L3-G12 -> a JSON report.

G1-G6, G9-G12 check the ruler and the data; G7 and G8 are wiring checks that use named models to
show information really flows. Which model is better on synthetic data is reported, not gated.
"""

from __future__ import annotations
from tre_config import param

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from episode_contract import contact_b, finger_probe, material_a, tactile_out

from . import l3_metrics as M
from .ablation import shuffle_B, shuffle_memory

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "layer3"
EPISODES = ROOT / "episodes"
REPORT = ROOT / "m0prime_report.json"
SIGMA_F = param("response.sigma_f_n")
SIGMA_PX = param("response.sigma_px")
HELDOUT_MATERIALS = tuple(param("materials.held_out"))


def load_episodes(root: Path = EPISODES) -> list:
    from episode_contract import EpisodeV2

    seen, out = set(), []
    for d in sorted(root.iterdir()):
        meta = json.loads((d / "episode.json").read_text(encoding="utf-8"))
        rec = meta["field_ref"]["record_dir"]
        out.append(EpisodeV2.load(d, verify_record=rec not in seen))     # one full wire check per record
        seen.add(rec)
    return out


def splits(episodes) -> dict:
    def depth(e):
        return float(e.tags.get("depth_m") or 0.0)

    def rate(e):
        return float(e.tags.get("rate_mps") or 0.0)

    return {
        "heldout_material": ([e for e in episodes if e.a.material_id not in HELDOUT_MATERIALS],
                             [e for e in episodes if e.a.material_id in HELDOUT_MATERIALS]),
        "heldout_rate": ([e for e in episodes if not math.isclose(rate(e), param("validation.heldout_rate_mps"))],
                         [e for e in episodes if math.isclose(rate(e), param("validation.heldout_rate_mps"))]),
        "heldout_depth": ([e for e in episodes if not math.isclose(depth(e), param("validation.heldout_depth_m"))],
                          [e for e in episodes if math.isclose(depth(e), param("validation.heldout_depth_m"))]),
    }


def evaluate(model, test):
    preds = [model.predict(e.query()) for e in test]
    res = M.pooled(test, preds)
    marker = [M.rms((p.marker_disp_px - e.out.marker_disp_px)[e.out.marker_valid]) for e, p in zip(test, preds)]
    valid = [m for m in marker if m is not None]
    res["marker_rmse_px"] = float(np.sqrt(np.mean(np.square(valid)))) if valid else None
    return res, preds


def _seg_rmse(model, queries, eps, segs):
    errs = []
    for q, e in zip(queries, eps):
        err = M.fn_error(e, model.predict(q))
        m = np.zeros_like(err, bool)
        for s in segs:
            m |= M.state_mask(e, s)
        errs.append(err[m])
    return M.rms(np.concatenate(errs))


def wire_break_check(episodes) -> dict:
    """L3-G5: tamper one layer 2 record (a non-timing array) and prove the loaded episode is refused.

    The episode is the first one in the dataset; its record is copied, ``depth_m[0]`` is scaled by
    a configured factor, and ``verify_field_ref`` (the check ``EpisodeV2.load`` runs) must raise. The gate's value
    is that outcome, never a constant."""
    import shutil
    import tempfile

    from episode_contract.episode import verify_field_ref

    src = Path(episodes[0].record_path)
    tmp = Path(tempfile.mkdtemp()) / src.name
    shutil.copytree(src, tmp)
    try:
        with np.load(tmp / "contact_field.npz") as z:
            arrays = {k: z[k] for k in z.files}
        arrays["depth_m"] = arrays["depth_m"].astype(np.float64)
        arrays["depth_m"][0] *= param("validation.depth_fault")
        np.savez_compressed(tmp / "contact_field.npz", **arrays)
        tampered = replace(episodes[0], record_path=tmp)
        try:
            verify_field_ref(tampered)
            detected, reason = False, "tampered record was accepted"
        except ValueError as exc:
            detected = "field_ref content hash mismatch" in str(exc)
            reason = "field_ref content hash mismatch" if detected else str(exc)
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    return {"detected": detected, "record": src.name, "reason": reason}


def marker_pooled(model, episodes) -> float | None:
    """Pooled contact-frame marker RMSE (px) over the episodes handed in.

    Pooling is across *pixels*, and the caller passes one action type at a time: press and stroke are
    never mixed into one number.
    """
    acc = []
    for e in episodes:
        m = M.contact_mask(e)[:, None] & np.asarray(e.out.marker_valid, bool)
        if not m.any():
            continue
        p = model.predict(e.query())
        acc.append((p.marker_disp_px - e.out.marker_disp_px)[m].ravel())
    return float(np.sqrt(np.mean(np.concatenate(acc) ** 2))) if acc else None


def marker_variant(model, **overrides):
    """A fitted candidate with the marker branch switched: ``w_marker=None`` + no constant = the
    uncorrected baseline (must-fail 1); ``marker_use_constant=True`` = train-mean coefficients, no
    feature regression (must-fail 2); ``marker_on_any_action=True`` = the stroke field on press
    (must-fail 3)."""
    from forward_models.l3_models import ResidualABModel

    m = ResidualABModel()
    for attr in ("w", "mean", "scale", "marker_mean", "marker_basis", "w_marker", "marker_k",
                 "marker_k_rule", "marker_const"):
        if hasattr(model, attr):
            setattr(m, attr, getattr(model, attr))
    for k, v in overrides.items():
        setattr(m, k, v)
    return m


def run(write: bool = True) -> dict:
    from forward_models.analytic_ab import AnalyticABBaseline
    from forward_models.l3_models import (IgnoreB, IgnoreMemoryA, ResidualABModel, SynthOracle3,
                                          UnloadScaled, ZeroModel3)

    t0 = time.perf_counter()
    from .provenance import verified, read, bind, require, digest
    fp_now = verified(EPISODES)
    g6_file = ROOT / "g6_report.json"
    g6_all = bind(read(g6_file), fp_now)
    eps = load_episodes()
    sp = splits(eps)
    train, test = sp["heldout_material"]
    results = {}
    for m in (ZeroModel3(), AnalyticABBaseline(), ResidualABModel(), SynthOracle3()):
        m.fit(train)
        res, _ = evaluate(m, test)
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
    cand = ResidualABModel()
    cand.fit(train)
    base_res, _ = evaluate(cand, test)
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
    cand2 = ResidualABModel()
    cand2.fit(train)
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
    res_sab, _ = evaluate(sab, test)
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
    cand_mk = ResidualABModel()
    cand_mk.fit(train)
    base_mk = AnalyticABBaseline()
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
                  "marker_gain_is_bias_absorption": "the stroke gain is the low-rank field absorbing the "
                                                    "sticking segment (Mindlin) and the Coulomb limit that "
                                                    "the analytic baseline lacks (it only has "
                                                    "ft = -mu_k*fn*sliding). Real data cannot be assumed to "
                                                    "carry the same bias",
                  "marker_remaining_gap": "compare stroke error with the configured noise floor: the residual "
                                          "amplitude of the held-out materials has no counterpart in the "
                                          "training set, and a linear PCA basis plus a linear regression "
                                          "cannot extrapolate to unseen material combinations",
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
    if write:
        require(verified(EPISODES) == fp_now and read(g6_file) == g6_all, "inputs changed during M0 prime")
        report["result_digest"] = digest(report)
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("M0' gates:")
    for k, v in gates.items():
        print(f"  {k:36s} {v}")
    print("wiring:", json.dumps(report["wiring"], default=float))
    print(f"m0prime_passed = {report['all_passed']}  ({report['passed']}/{report['of']})  -> {REPORT}")
    return report


if __name__ == "__main__":
    raise SystemExit(0 if run()["all_passed"] else 1)
