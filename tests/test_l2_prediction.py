"""Prediction and approach direction, G25 through G27."""

import numpy as np
import pytest

from contact_field.acceptance_quantities import (_prediction, g25_gap_mesh_matches_layer1, g26_ttc_predicts_onset,
                                                 g27_predicted_point_is_onset_point)
from contact_field.objects import HalfSpace
from contact_field.prediction import approach, time_to_contact
from contact_field.run import default_grid, run_scenario
from contact_field.state import STATE_PARAMS
from world.scenarios import classic_matrix
from tre_config import param

CASE = param("tests.l2_prediction")


@pytest.fixture(scope="module")
def matrix_runs():
    grid, out, fingertip = default_grid(param("geometry.grid.binning")), [], None
    for scenario in classic_matrix():
        world, record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        out.append((scenario, world, record, field))
    return out


def test_ttc_and_approach_rules():
    g, on = STATE_PARAMS["g_near_m"], STATE_PARAMS["vn_on_mps"]
    assert time_to_contact(CASE["gap_m"], -CASE["speed_mps"]) == pytest.approx(CASE["expected_ttc_s"])
    assert time_to_contact(g * CASE["far_scale"], -CASE["speed_mps"]) is None                     # too far
    assert time_to_contact(CASE["gap_m"], -CASE["slow_scale"] * on) is None                   # too slow
    assert time_to_contact(CASE["gap_m"], +CASE["speed_mps"]) is None                       # moving away
    assert time_to_contact(-CASE["overlap_m"], -CASE["speed_mps"]) is None                        # already in contact
    n = np.array([0, 0, 1.0])
    d, a = approach(np.array([0, 0, -CASE["speed_mps"]]), n)
    assert a == pytest.approx(0.0) and np.allclose(d, [0, 0, -1])
    assert approach(np.array([CASE["speed_mps"], 0, 0]), n)[1] == pytest.approx(90.0)
    assert approach(np.array([0, 0, CASE["speed_mps"]]), n)[1] == pytest.approx(180.0)
    assert approach(np.array([0, 0, -CASE["direction_scale"] * on]), n) == (None, None)


def test_g25_gap_mesh_equals_layer1_gap_on_every_frame(matrix_runs):
    for scenario, world, record, _ in matrix_runs:
        result = g25_gap_mesh_matches_layer1(world, record)
        assert result["status"] == "pass", (scenario.name, result)


def test_g25_wrong_pose_fails(matrix_runs):
    _, world0, record0, _ = matrix_runs[CASE["flat_case"]]
    _, world_tilted, _, _ = matrix_runs[CASE["tilted_case"]]
    bad = g25_gap_mesh_matches_layer1(world0, record0, R_override=world_tilted.R)
    assert bad["status"] == "fail" and bad["max_error_m"] > CASE["min_fault_m"]


def test_g26_ttc_predicts_onset_and_example_value(matrix_runs):
    for scenario, world, record, field in matrix_runs:
        result = g26_ttc_predicts_onset(world, record, field)
        assert result["status"] == "pass", (scenario.name, result)
    _, world, record, field = matrix_runs[CASE["flat_case"]]
    i = int(np.argmin(np.abs(record.t_s - CASE["check_time_s"])))
    prediction = _prediction(world, record, field, i, HalfSpace())
    assert prediction.ttc_s == pytest.approx(CASE["expected_ttc_s"], abs=CASE["max_time_error_s"])


def test_g26_approach_rate_extrapolation_fails(matrix_runs):
    _, world, record, field = matrix_runs[CASE["flat_case"]]
    bad = g26_ttc_predicts_onset(world, record, field, vn_override=CASE["wrong_rate_mps"])   # approach-segment rate
    assert bad["status"] == "fail" and bad["max_frames"] >= CASE["min_fault_frames"]


def test_g27_predicted_point_is_the_onset_point(matrix_runs):
    for scenario, world, record, field in matrix_runs:
        result = g27_predicted_point_is_onset_point(world, record, field)
        assert result["status"] == "pass", (scenario.name, result)


def test_g27_other_angle_prediction_fails(matrix_runs):
    _, world0, record0, field0 = matrix_runs[CASE["flat_case"]]
    _, worldm, recordm, fieldm = matrix_runs[CASE["opposite_case"]]
    on = int(np.argmax(fieldm.n_contact > 0))
    p = _prediction(worldm, recordm, fieldm, on - 1, HalfSpace()).point_body_m
    bad = g27_predicted_point_is_onset_point(world0, record0, field0, p_pred_body=p)
    assert bad["status"] == "fail" and bad["nearest_m"] > CASE["min_nearest_m"]
