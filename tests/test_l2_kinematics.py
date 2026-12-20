"""Normal and tangential relative velocities, G14 and G15."""

from dataclasses import replace

import numpy as np
import pytest

from contact_field.acceptance_quantities import THRESHOLDS_Q, g14_vn_matches_program
from contact_field.kinematics import decompose, point_velocity, program_velocity
from contact_field.objects import HalfSpace
from contact_field.run import compute_record, default_grid, run_scenario
from world.scenarios import PressProgram, PressScenario, classic_matrix
from world.trajectory import gap_at
from tre_config import param

CASE = param("tests.l2_kinematics")


@pytest.fixture(scope="module")
def grid():
    return default_grid(param("geometry.grid.binning"))


@pytest.fixture(scope="module")
def matrix_runs(grid):
    out, fingertip = [], None
    for scenario in classic_matrix():
        world, record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        out.append((scenario, record, field))
    return out


def test_decompose_sign_and_orthogonality():
    n = np.array(CASE["normals"])
    v = np.array(CASE["velocities_mps"])
    vn, vt = decompose(v, n)
    assert vn[0] == pytest.approx(CASE["approach_mps"])                      # towards the object: negative
    assert vn[1] == pytest.approx(CASE["leave_mps"])                       # away: positive
    np.testing.assert_allclose(vt[0], 0, atol=1e-18)
    np.testing.assert_allclose(vt[1], CASE["tangent_mps"], atol=1e-18)
    np.testing.assert_allclose(np.einsum("ij,ij->i", vt, n), 0, atol=1e-15)
    np.testing.assert_allclose(vn[:, None] * n + vt, v, atol=1e-15)


def test_point_velocity_subtracts_object_surface_velocity():
    x = np.array(CASE["position_m"])
    moving = HalfSpace(velocity_mps=tuple(CASE["surface_mps"]))
    v = point_velocity(x, np.zeros(3), np.array(CASE["body_mps"]), None, moving)
    np.testing.assert_allclose(v, CASE["relative_mps"] * 2, atol=1e-18)


def _rotation_case(omega_drop=False):
    """Pure rotation about world z through t: closed form v = w * (-ry, rx, 0)."""
    t = np.array(tuple(CASE["centre_m"]))
    w = CASE["angular_rate"]                                                      # rad/s
    r = np.array(CASE["offsets_m"])
    expected = w * np.column_stack([-r[:, 1], r[:, 0], np.zeros(3)])
    plate = HalfSpace()
    v = point_velocity(r + t, t, np.zeros(3), None if omega_drop else np.array([0, 0, w]), plate)
    vn, vt = decompose(v, plate.normal(r + t))
    rel = np.linalg.norm(vt - expected, axis=1).max() / np.linalg.norm(expected, axis=1).max()
    return rel, vn


def test_g15_rotation_term_matches_closed_form_and_dropping_it_fails():
    rel, vn = _rotation_case()
    assert rel <= THRESHOLDS_Q["g15_rotation_rel"]
    np.testing.assert_allclose(vn, 0, atol=1e-18)                # rotation about the plate normal: no vn
    rel_bad, _ = _rotation_case(omega_drop=True)                 # must-fail: no omega x r
    assert rel_bad > THRESHOLDS_Q["g15_rotation_rel"]


def test_program_velocity_matches_gap_slope():
    program = PressProgram(depth_m=CASE["depth_m"])
    t = np.arange(1, CASE["samples"]) * CASE["period_s"]
    rate, phase = program_velocity(program, t)
    _, phase_ref = gap_at(program, t)
    np.testing.assert_array_equal(phase, phase_ref)
    h = CASE["delta_s"]
    g_plus, _ = gap_at(program, t + h)
    g_minus, _ = gap_at(program, t - h)
    same = (gap_at(program, t + h)[1] == phase) & (gap_at(program, t - h)[1] == phase)
    np.testing.assert_allclose(rate[same], ((g_plus - g_minus) / (2 * h))[same], atol=1e-9)
    assert set(np.round(rate * 1e3, 9)) == set(CASE["rates_mm_per_s"])


def test_g14_vn_matches_program_on_the_matrix(matrix_runs):
    for scenario, record, field in matrix_runs:
        result = g14_vn_matches_program(record, field)
        assert result["status"] == "pass", (scenario.name, result)
        tol = THRESHOLDS_Q["g14_vn_vs_program_mps"]
        assert result["per_phase"]["press"]["vn_mean_mps"] == pytest.approx(-CASE["press_speed_mps"], abs=tol)
        assert result["per_phase"]["hold"]["vn_mean_mps"] == pytest.approx(0.0, abs=tol)
        assert result["per_phase"]["release"]["vn_mean_mps"] == pytest.approx(CASE["press_speed_mps"], abs=tol)


def test_g14_catches_flipped_normal_and_scaled_velocity(grid):
    """Reject a reversed normal and a scaled velocity."""
    scenario = PressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["fault_depth_m"]))
    _, record, field = run_scenario(scenario, grid)
    assert g14_vn_matches_program(record, field)["status"] == "pass"

    class FlippedNormalPlate(HalfSpace):          # same contact region, normal pointing into the plate
        def normal(self, points):
            return -super().normal(points)

    flipped = compute_record(record, grid, FlippedNormalPlate())
    bad = g14_vn_matches_program(record, flipped)
    assert bad["status"] == "fail" and bad["max_error_mps"] > CASE["min_flip_error"]

    faster = compute_record(replace(record, fingertip_vel_mps=record.fingertip_vel_mps * CASE["speed_scale"]), grid)
    bad = g14_vn_matches_program(record, faster)
    assert bad["status"] == "fail" and CASE["min_scale_error"] < bad["max_error_mps"] < CASE["max_scale_error"]
