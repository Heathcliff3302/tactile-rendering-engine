"""Compare geometry at common timestamps and reject mistimed records."""

import numpy as np
import pytest

from contact_field.kinematics import program_velocity
from contact_field.objects import Sphere
from contact_field.run import compute_record, default_grid, run_scenario
from world.camera_clock import FPS, camera_clock_record, camera_clock_stroke_record, camera_times
from world.run import BallPressWorld, BallStrokeWorld, PressWorld
from world.scenarios import BallPressScenario, BallStrokeScenario, PressProgram, PressScenario, StrokeProgram
from world.trajectory import program_rate
from tre_config import param

CASE = param("tests.l3_w2_clock")

GEOMETRY = ("max_depth_visible_m", "area_gel_m2", "footprint_m2", "gap_mesh_m",
            "contact_point_x_b", "contact_point_y_b", "contact_point_z_b")


def coincident_times(cam_t_s, slow_t_s):
    """Sample times represented exactly on both clocks."""
    out = []
    for j in range(1, int(np.floor(max(cam_t_s[-1], slow_t_s[-1])) // CASE["interval_s"]) + 1):
        t = CASE["interval_s"] * j
        if np.any(cam_t_s == t) and np.any(slow_t_s == t):
            out.append(t)
    return out


def assert_coincident(cam_record, slow_record, cam_field, slow_field):
    """Verify direct timestamp division and matching geometry at common times."""
    clock = cam_record.metadata.get("clock") or {}
    assert clock.get("fps") == FPS, clock
    k = np.arange(len(cam_record.t_s))
    np.testing.assert_array_equal(cam_record.t_s, k / FPS)
    times = coincident_times(cam_record.t_s, slow_record.t_s)
    assert times, "no coincident time in both records"
    in_contact = 0
    for t in times:
        i = int(np.argmin(np.abs(cam_record.t_s - t)))
        m = int(np.argmin(np.abs(slow_record.t_s - t)))
        assert cam_record.t_s[i] == slow_record.t_s[m] == t
        for col in GEOMETRY:
            a, b = cam_field.tables["frames"][col][i], slow_field.tables["frames"][col][m]
            assert np.array_equal(a, b, equal_nan=True), (t, col, a, b)
        in_contact += bool(np.isfinite(cam_field.tables["frames"]["contact_point_x_b"][i]))
    assert in_contact >= 1, "no coincident time is in contact"


@pytest.fixture(scope="module")
def grids():
    return default_grid(param("geometry.grid.binning"))


@pytest.fixture(scope="module")
def plate_pair(grids):
    scenario = PressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["depth_m"]))
    _, slow, slow_field = run_scenario(scenario, grids)
    world = PressWorld(scenario)
    cam = camera_clock_record(world, world.program, camera_times(CASE["press_duration_s"]))
    field = compute_record(cam, grids, gel_vertices_body=world.fingertip.vertices_m("gel"))
    return world, slow, slow_field, cam, field


@pytest.fixture(scope="module")
def ball_pair(grids):
    scenario = BallPressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["depth_m"]))
    _, slow, slow_field = run_scenario(scenario, grids)
    world = BallPressWorld(scenario)
    cam = camera_clock_record(world, world.program, camera_times(CASE["press_duration_s"]))
    field = compute_record(cam, grids, Sphere.from_ball(scenario.ball),
                           gel_vertices_body=world.fingertip.vertices_m("gel"))
    return world, slow, slow_field, cam, field


@pytest.fixture(scope="module")
def stroke_pair(grids):
    scenario = BallStrokeScenario(program=StrokeProgram(depth_m=CASE["depth_m"], length_m=CASE["length_m"],
                                                        stroke_rate_mps=CASE["stroke_speed_mps"]))
    _, slow, slow_field = run_scenario(scenario, grids)
    world = BallStrokeWorld(scenario)
    cam = camera_clock_stroke_record(world, world.stroke_program, camera_times(CASE["stroke_duration_s"]))
    field = compute_record(cam, grids, Sphere.from_ball(scenario.ball),
                           gel_vertices_body=world.fingertip.vertices_m("gel"))
    return world, slow, slow_field, cam, field


def test_camera_times_are_direct_division_and_hit_common_times_exactly():
    t = camera_times(CASE["clock_duration_s"])
    np.testing.assert_array_equal(t, np.arange(len(t)) / CASE["fps"])
    for j in CASE["interval_indices"]:
        assert t[CASE["camera_stride"] * j] == CASE["interval_s"] * j == CASE["pose_stride"] * j * CASE["pose_period_s"]
    assert FPS == CASE["fps"]


def test_w2_geometry_is_bit_identical_to_reference_plate(plate_pair):
    _, slow, slow_field, cam, field = plate_pair
    assert_coincident(cam, slow, field, slow_field)


def test_w2_geometry_is_bit_identical_to_reference_ball(ball_pair):
    """Check the ball geometry at common times."""

    _, slow, slow_field, cam, field = ball_pair
    assert_coincident(cam, slow, field, slow_field)


def test_w2_geometry_is_bit_identical_to_reference_stroke(stroke_pair):
    """Check a stroke on the camera clock."""
    _, slow, slow_field, cam, field = stroke_pair
    assert_coincident(cam, slow, field, slow_field)


def test_w2_velocity_equals_the_analytic_program(plate_pair):
    _, _, _, cam, field = plate_pair
    rate, _ = program_velocity(PressProgram(depth_m=CASE["depth_m"]), cam.t_s)
    fr = field.tables["frames"]
    contact = np.asarray(fr["contact_visible"], bool)
    assert contact.sum() > CASE["min_contact"]
    assert np.abs(fr["vn_mps"][contact] - rate[contact]).max() <= 1e-9
    np.testing.assert_allclose(cam.fingertip_vel_mps[:, 2], rate, atol=1e-15)
    np.testing.assert_array_equal(program_rate(PressProgram(depth_m=CASE["depth_m"]), cam.t_s)[0], rate)


def test_w2_stroke_velocity_is_analytic_and_keeps_the_indentation(stroke_pair):
    """The stroke camera clock's velocity is analytic: along it the layer 1 gap does not change
    (constant indentation, the servo's dz/dx * dx/dt), the lateral part is the stroke rate, and the
    indentation itself is exactly the depth. vn at the contact point p_c is not the gap rate
    (p_c is the depth-weighted centroid, not the gap's closest vertex) and is only reported."""
    world, _, _, cam, field = stroke_pair
    from world.trajectory import STROKE_PHASES

    fr = field.tables["frames"]
    stroke = np.flatnonzero((cam.phase == STROKE_PHASES.index("stroke")) & np.asarray(fr["contact_visible"], bool))
    assert stroke.size > CASE["min_stroke"]
    v = cam.fingertip_vel_mps[stroke]
    np.testing.assert_allclose(v[:, :2] @ np.array([1.0, 0.0]), CASE["stroke_speed_mps"], rtol=0, atol=1e-15)
    h = CASE["delta_s"]            # small: the gap is a min over mesh vertices, piecewise smooth
    rate = [(world.sphere_distance(world._gel, cam.fingertip_pos_m[i] + cam.fingertip_vel_mps[i] * h)
             - world.sphere_distance(world._gel, cam.fingertip_pos_m[i] - cam.fingertip_vel_mps[i] * h)) / (2 * h)
            for i in stroke]
    assert np.abs(rate).max() <= 1e-8                                   # gap constant along the analytic v
    flat = [(world.sphere_distance(world._gel, cam.fingertip_pos_m[i] + np.r_[v[k, :2], 0.0] * h)
             - world.sphere_distance(world._gel, cam.fingertip_pos_m[i] - np.r_[v[k, :2], 0.0] * h)) / (2 * h)
            for k, i in enumerate(stroke)]
    assert np.abs(flat).max() > CASE["min_gap_drift"]                                     # must-fail: without the servo's vz
    np.testing.assert_allclose(np.asarray(fr["indentation_nominal_m"], float)[stroke], CASE["hold_depth_m"], rtol=0, atol=1e-12)


def test_w2_integer_hz_resampling_is_caught_by_the_detector(plate_pair, grids):
    """The detector must reject the wrong frame rate."""
    world, slow, slow_field, _, _ = plate_pair
    t_wrong = np.arange(int(np.floor(CASE["press_duration_s"] * CASE["wrong_fps"])) + 1) / CASE["wrong_fps"]
    cam = camera_clock_record(world, world.program, t_wrong)
    field = compute_record(cam, grids, gel_vertices_body=world.fingertip.vertices_m("gel"))
    with pytest.raises(AssertionError):
        assert_coincident(cam, slow, field, slow_field)


def test_w2_half_frame_shift_is_caught_by_the_detector(plate_pair, grids):
    """The detector must reject a half-frame shift."""
    world, slow, slow_field, _, _ = plate_pair
    t_half = (np.arange(CASE["shifted_count"]) + 0.5) / CASE["fps"]
    cam = camera_clock_record(world, world.program, t_half)
    field = compute_record(cam, grids, gel_vertices_body=world.fingertip.vertices_m("gel"))
    with pytest.raises(AssertionError):
        assert_coincident(cam, slow, field, slow_field)


def test_w2_finite_difference_velocity_fails_at_a_phase_corner(plate_pair):
    """Finite differencing at a phase change must disagree with the analytic velocity."""
    world, _, _, cam, _ = plate_pair
    cam.fingertip_vel_mps = np.gradient(cam.fingertip_pos_m, cam.t_s, axis=0)
    field = compute_record(cam, default_grid(param("geometry.grid.binning")), gel_vertices_body=world.fingertip.vertices_m("gel"))
    rate, _ = program_velocity(PressProgram(depth_m=CASE["depth_m"]), cam.t_s)
    fr = field.tables["frames"]
    contact = np.asarray(fr["contact_visible"], bool)
    assert np.abs(fr["vn_mps"][contact] - rate[contact]).max() > CASE["min_velocity_error"]
