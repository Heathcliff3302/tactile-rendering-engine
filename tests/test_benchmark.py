import numpy as np
import pytest

from benchmark import Accumulator, evaluate, evidence_class, random_split, split_by_material, split_by_tag
from benchmark.run_m0 import run
from forward_models import HertzHalfSpaceBaseline, KNNModel, SynthOracle, ZeroModel
from forward_models.base import Prediction
from synth import SynthConfig, make_dataset
from tre_config import param

CASE = param("tests.benchmark")


@pytest.fixture(scope="module")
def episodes():
    return make_dataset(seed=CASE["dataset_seed"], presses_per_material=CASE["presses"], strokes_per_material=CASE["strokes"])


def test_accumulator_squares_residuals():
    acc = Accumulator()
    acc.add("x", np.array(CASE["residuals"]))
    assert acc.rms("x") == pytest.approx(CASE["expected_rms"])


def test_material_split_is_disjoint(episodes):
    train, test = split_by_material(episodes, [CASE["holdout"]])
    assert {e.material.material_id for e in test} == {CASE["holdout"]}
    assert CASE["holdout"] not in {e.material.material_id for e in train}


def test_split_rejects_empty_side(episodes):
    with pytest.raises(ValueError):
        split_by_material(episodes, ["no_such_material"])
    with pytest.raises(ValueError):
        split_by_tag(episodes, "location_cell", ["r9c9"])


def test_perfect_prediction_scores_zero(episodes):
    class Echo:
        model_id, role = "echo", "reference"

        def fit(self, train):
            self.table = {e.episode_id: e for e in [*train, *test]}

        def predict(self, query):
            e = self.table[query.episode_id]
            return Prediction(np.nan_to_num(e.marker_disp_m), e.force_n, e.depth_m)

    train, test = random_split(episodes, seed=CASE["split_seed"])
    r = evaluate(Echo(), train, test)
    assert r["marker_rmse_mm"] == 0 and r["fz_rmse_n"] == 0 and r["depth_rmse_mm"] == 0


def test_oracle_sits_at_noise_floor(episodes):
    cfg = SynthConfig()
    r = evaluate(SynthOracle(), *split_by_material(episodes, [CASE["noise_material"]]))
    assert r["marker_rmse_mm"] == pytest.approx(cfg.marker_noise_m * 1e3, rel=CASE["marker_error_rel"])
    assert r["fz_rmse_n"] == pytest.approx(cfg.force_noise_n, rel=CASE["force_error_rel"])


def test_candidates_beat_zero(episodes):
    train, test = split_by_material(episodes, [CASE["transfer_material"]])
    zero = evaluate(ZeroModel(), train, test)
    for model in (HertzHalfSpaceBaseline(), KNNModel()):
        r = evaluate(model, train, test)
        assert r["marker_rmse_contact_mm"] < zero["marker_rmse_contact_mm"]
        assert r["fz_rmse_n"] < zero["fz_rmse_n"]


def test_hertz_baseline_recovers_modulus_on_textbook_data():
    textbook = SynthConfig(thin_layer=False, bulge_coeff=0.0)
    eps = make_dataset(seed=CASE["oracle_seed"], presses_per_material=CASE["presses"], strokes_per_material=0, config=textbook)
    model = HertzHalfSpaceBaseline()
    model.fit(eps)
    assert model.gel_modulus_pa == pytest.approx(eps[0].sensor.gel_youngs_modulus_pa.value, rel=CASE["modulus_rel"])


def test_oracle_refuses_real_data(episodes):
    real = make_dataset(seed=CASE["source_seed"], presses_per_material=1, strokes_per_material=0)[:1]
    real[0].source = "external_recording"
    with pytest.raises(ValueError):
        SynthOracle().fit(real)
    assert evidence_class(real) == "real_fingertip_data"
    assert evidence_class([*real, *episodes]) == "mixed_synthetic_and_real"


def test_m0_gates_pass_and_sabotage_is_caught():
    report = run(presses_per_material=CASE["presses"], strokes_per_material=CASE["strokes"], write=False)
    assert report["m0_passed"], report["m0_gates"]
    assert report["evidence_class"] == "pipeline_check_only"
    assert report["sabotage"]["marker_rel_rmse_contact"] > CASE["sabotage_limit"]
