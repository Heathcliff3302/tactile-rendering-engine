"""Analytic baseline, segmented metrics, ablations and the M0 prime report."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmark import l3_metrics as M
from benchmark.ablation import MEMORY_SLOTS, shuffle_B, shuffle_memory
from contact_field.run import default_grid
from episode_contract import EpisodeV2
from forward_models.analytic_ab import AnalyticABBaseline, analytic_fn
from forward_models.l3_models import IgnoreB, ResidualABModel, UnloadScaled, ZeroModel3
from tre_config import param

CASE = param("tests.l3_t6_t7")

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "layer3"
REPORT = ROOT.parent / "s2-r3" / "m0prime_report.json"
PRESS = CASE["reference_press"]
PRESS2 = CASE["second_press"]
STEEL = CASE["rigid_press"]
STROKE = CASE["reference_stroke"]


@pytest.fixture(scope="module")
def eps():
    if not (ROOT / "episodes" / PRESS).exists():
        pytest.skip("layer 3 episodes not generated in this checkout")
    return [EpisodeV2.load(ROOT / "episodes" / n) for n in (PRESS, PRESS2, STEEL, STROKE)]


def test_baseline_beats_zero_on_fn_and_markers(eps):
    zero = ZeroModel3()
    base = AnalyticABBaseline()
    for e in eps:
        q = e.query()
        rz = M.evaluate(e, zero.predict(q))
        rb = M.evaluate(e, base.predict(q))
        assert rb["fn_all_rmse_n"] < rz["fn_all_rmse_n"], e.episode_id
        assert rb["marker_rmse_px"] < rz["marker_rmse_px"], e.episode_id


def test_baseline_reads_a(eps):
    """A must change the prediction: a rigid material and a soft one differ at the same geometry."""
    e = eps[0]
    q = e.query()
    soft = AnalyticABBaseline().predict(q).fn
    rigid_slots = dict(q.a.slots)
    from episode_contract.material_a import given, not_applicable

    rigid_slots["rigid"] = given(True, "synthetic")
    rigid_slots["compliance_pa_inv"] = not_applicable("rigid")
    from episode_contract.material_a import MaterialA

    qr = replace(q, a=MaterialA(q.a.material_id, q.a.name, rigid_slots, q.a.notes))
    stiff = AnalyticABBaseline().predict(qr).fn
    c = np.isfinite(soft) & np.isfinite(stiff)
    assert np.mean(np.abs(stiff[c] - soft[c])) > CASE["min_force_delta_n"]


def test_segmented_metrics_and_unload_hysteresis(eps):
    e = eps[0]
    res = M.evaluate(e, AnalyticABBaseline().predict(e.query()))
    for seg in ("pressing", "holding", "releasing"):
        assert res[f"fn_{seg}_frames"] > 0 and res[f"fn_{seg}_rmse_n"] is not None
    assert res["unload_hysteresis_n"] is not None and res["unload_hysteresis_n"] > 0


def test_unload_scaled_sabotage_exceeds_oracle_error_limit(eps):
    """The release fault must increase normal force error relative to the oracle."""
    from forward_models.l3_models import SynthOracle3

    oracle = SynthOracle3()
    presses = [e for e in eps if e.tags["action"] == "press"]
    sab = UnloadScaled()
    o = M.rms([M.evaluate(e, oracle.predict(e.query()))["fn_releasing_rmse_n"] for e in presses])
    s = M.rms([M.evaluate(e, sab.predict(e.query()))["fn_releasing_rmse_n"] for e in presses])
    assert s >= CASE["oracle_multiplier"] * o, (o, s)


def test_b_shuffle_changes_the_layer2_inputs_and_keeps_length(eps):
    """Shuffle contact histories within the same material and action."""
    pair = [e for e in eps if e.episode_id.startswith(CASE["press_prefix"])]
    assert len(pair) == 2
    qs = shuffle_B(pair, np.random.default_rng(CASE["permutation_seed"]))
    donor = [e for e in pair if e is not pair[0]]
    for q, e in zip(qs, pair):
        assert len(q.t_s) == len(e.query().t_s)
        assert q.b.shape[1] == 15 and q.b_available.shape == q.b.shape
        assert not np.array_equal(q.b, e.query().b)          # geometry really came from the other one
        assert q.field_ref["record_dir"] != e.query().field_ref["record_dir"]


def test_memory_shuffle_preserves_other_slots_and_stays_valid(eps):
    qs = shuffle_memory(eps, np.random.default_rng(CASE["memory_seed"]))
    for e, q in zip(eps, qs):
        assert q.a.to_arrays()[1].shape == (13,)                # re-validated by MaterialA
        for s in ("compliance_pa_inv", "friction_static", "friction_kinetic"):
            assert q.a.get(s) == e.a.get(s)


def test_m0prime_report_all_gates_pass_and_wiring_numbers():
    if not REPORT.is_file():
        assert not ((ROOT / "matrix.json").is_file() and (ROOT / "m0prime_report.json").is_file()), (
            f"Sealed matrix and S2-r2 report exist but S2-r3 delivery is missing: {REPORT}")
        pytest.skip("S2-r3 report not generated in this checkout")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    assert rep["scorer"] == "S2-r3"
    assert rep["all_passed"] and rep["passed"] == rep["of"] == 12
    assert rep["evidence_class"] == "pipeline_check_only"

    assert rep["wiring"]["b_shuffle_ratio"] >= CASE["min_shuffle"]
    assert rep["wiring"]["ignore_b_fails"] and rep["wiring"]["ignore_b_ratio"] < CASE["max_ignored"]
    assert rep["wiring"]["a_memory_shuffle_ratio"] >= CASE["min_memory_shuffle"]
    assert rep["wiring"]["ignore_memory_a_ratio"] < CASE["max_ignored_memory"]
    assert rep["wiring"]["unload_to_oracle_ratio"] >= CASE["oracle_multiplier"]
    assert rep["wiring"]["unload_to_oracle_ratio"] > rep["wiring"]["unload_vs_all"][1]
    # the models: baseline beats zero, oracle lands on the noise floor
    r = rep["results"]
    assert r["synthetic_oracle_v3"]["fn_all_rmse_n"] <= CASE["oracle_noise_multiplier"] * CASE["noise_n"]
    assert r["synthetic_oracle_v3"]["marker_rmse_px"] <= CASE["oracle_noise_multiplier"] * CASE["noise_px"]
    assert r["analytic_ab_v1"]["fn_all_rmse_n"] < r["zero_v1"]["fn_all_rmse_n"]
