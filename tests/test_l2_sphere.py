"""Ball probe checks, G22 through G24."""

import numpy as np
import pytest

from contact_field.acceptance import THRESHOLDS
from contact_field.acceptance_quantities import THRESHOLDS_Q
from contact_field.acceptance_sphere import evaluate_sphere, g24_max_depth_matches_layer1
from contact_field.camera import FisheyeCamera, camera_frame_body
from contact_field.curvature import gel_curvature_map, gel_tensor_world, relative_curvature
from contact_field.field import ContactFieldEngine
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace, Sphere
from contact_field.points import contact_point, tangent_basis
from contact_field.reference import sphere_cap, two_sphere_cap
from contact_field.run import compute_record, default_grid, run_scenario
from world.fingertip import PARTS, FingertipModel
from world.scenarios import BallPressScenario, PressProgram, ball_matrix

from test_contact_field import SPHERE_REL, _uv_sphere, _write_stl
from tre_config import param

CASE = param("tests.l2_sphere")

R_GEL_MM, R_BALL_MM = CASE["radii_mm"]


@pytest.fixture(scope="module")
def grid():
    return default_grid(param("geometry.grid.binning"))


@pytest.fixture(scope="module")
def ball_runs(grid):
    out, fingertip = [], None
    for scenario in ball_matrix():
        world, record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        out.append((scenario, world, record, field))
    return out


@pytest.fixture(scope="module")
def sphere_gel(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gel_sphere")
    origin, basis = camera_frame_body()
    axis = basis[:, 2]
    centre = origin + CASE["offset_mm"] * axis
    _write_stl(tmp / f"{PARTS['gel'][0]}.stl", _uv_sphere(centre, R_GEL_MM, n=CASE["segments"]))
    far = _uv_sphere(np.array(CASE["far_centre_mm"]), CASE["far_radius_mm"], n=CASE["far_segments"])
    for part in PARTS["rigid"]:
        _write_stl(tmp / f"{part}.stl", far)
    g = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")), FingertipModel(asset_dir=tmp), use_cache=False)
    return g, centre * 1e-3, axis


def _ball_on_axis(centre_m, axis, depth_m, r_ball_m=R_BALL_MM * 1e-3):
    """Ball outside the gel sphere on its axis, overlapping it by ``depth``."""
    c2 = centre_m + (R_GEL_MM * 1e-3 + r_ball_m - depth_m) * axis
    return Sphere(center=tuple(c2), radius=r_ball_m)


def test_sphere_sdf_normal_curvature():
    s = Sphere(center=tuple(CASE["sphere_centre_m"]), radius=CASE["sphere_radius_m"])
    p = np.array(CASE["sample_points_m"])
    np.testing.assert_allclose(s.signed_distance(p), CASE["distances_m"], atol=1e-15)
    np.testing.assert_allclose(s.normal(p)[0], [0, 0, 1])
    k, _ = s.curvature(p)
    np.testing.assert_allclose(k, CASE["curvature"])
    T = s.curvature_tensor(np.array([0, 0, 0.0]))
    np.testing.assert_allclose(T, np.diag([CASE["curvature"], CASE["curvature"], 0.0]), atol=1e-12)
    np.testing.assert_allclose(HalfSpace().curvature(p)[0], 0.0)


def test_two_sphere_cap_closed_form():
    r1, d = CASE["cap_m"]
    assert two_sphere_cap(r1, CASE["flat_radius_m"], d) == pytest.approx(sphere_cap(r1, d)[0], rel=CASE["cap_rel"])

    assert two_sphere_cap(r1, r1, d) == pytest.approx(2 * np.pi * r1 * d / 2 * (2 * r1 - d) / (2 * r1 - d), rel=1e-12)


@pytest.mark.parametrize("depth_mm", CASE["depths_mm"])
def test_g22_relative_curvature_closed_form(sphere_gel, depth_mm):
    g, centre, axis = sphere_gel
    ball = _ball_on_axis(centre, axis, depth_mm * 1e-3)
    R = np.eye(3)
    idx, p_body, n_body, a = g.flat()
    f = ContactFieldEngine(g, ball).compute(R, np.zeros(3))
    hit = f.depth_m.ravel()[idx] > 0
    x, d = p_body[hit], f.depth_m.ravel()[idx][hit]
    w = a[hit] * np.abs(np.einsum("ij,ij->i", n_body[hit], f.normal_obj_world))
    pc = contact_point(x, w, d, ball)
    row = int(np.argmin(np.linalg.norm(x - pc, axis=1)))
    cmap = gel_curvature_map(g, use_cache=False)
    gel_T = gel_tensor_world(cmap, idx[hit][row], n_body[hit][row], R)
    n_c = -ball.normal(pc[None])[0]                        # gel outward normal at contact ~ -ball normal
    t1, t2 = tangent_basis(n_c, R)
    expected = R_GEL_MM * R_BALL_MM / (R_GEL_MM + R_BALL_MM) * 1e-3
    rel = relative_curvature(gel_T, ball.curvature_tensor(pc), t1, t2)
    assert rel.r_eq_m == pytest.approx(expected, rel=THRESHOLDS_Q["g22_req_rel"])
    gel_only = relative_curvature(gel_T, np.zeros((3, 3)), t1, t2)          # must-fail: gel curvature only
    assert abs(gel_only.r_eq_m / expected - 1) > THRESHOLDS_Q["g22_req_rel"]


@pytest.fixture(scope="module")
def sphere_gel_full(sphere_gel, tmp_path_factory):
    """Use the same synthetic gel on a full-resolution grid."""
    tmp = tmp_path_factory.mktemp("gel_sphere_full")
    origin, basis = camera_frame_body()
    _write_stl(tmp / f"{PARTS['gel'][0]}.stl", _uv_sphere(origin + CASE["offset_mm"] * basis[:, 2], R_GEL_MM, n=CASE["segments"]))
    far = _uv_sphere(np.array(CASE["far_centre_mm"]), CASE["far_radius_mm"], n=CASE["far_segments"])
    for part in PARTS["rigid"]:
        _write_stl(tmp / f"{part}.stl", far)
    return build_grid(FisheyeCamera(), FingertipModel(asset_dir=tmp), use_cache=False), sphere_gel[1], sphere_gel[2]


G23_DEPTHS_M = np.round(np.arange(*CASE["depth_range_mm"]), 3) * 1e-3


def _g23_slope(gel, expected):
    g, centre, axis = gel
    A, T, edge = [], [], False
    for d in G23_DEPTHS_M:
        f = ContactFieldEngine(g, _ball_on_axis(centre, axis, d)).compute(np.eye(3), np.zeros(3))
        A.append(f.area_m2)
        T.append(expected(d))
        edge |= f.touches_view_edge
    A, T = np.array(A), np.array(T)
    return float(A @ T / (T @ T)), A / T - 1, edge


@pytest.mark.parametrize("which", ["binned", "full"])
def test_g23_two_sphere_cap_area_regression_slope(sphere_gel, sphere_gel_full, which):
    gel = sphere_gel if which == "binned" else sphere_gel_full
    r1, r2 = R_GEL_MM * 1e-3, R_BALL_MM * 1e-3
    slope, per_depth, edge = _g23_slope(gel, lambda d: two_sphere_cap(r1, r2, d))
    assert not edge
    assert abs(slope - 1) <= SPHERE_REL, (which, slope, per_depth)          # per-depth errors: diagnostic only
    flat, _, _ = _g23_slope(gel, lambda d: sphere_cap(r1, d)[0])           # must-fail: plane formula
    assert abs(flat - 1) > SPHERE_REL


def test_g24_ball_runs_match_layer1_and_layer1_stays_valid(ball_runs):
    from contact_field.acceptance_quantities import evaluate_quantities
    from world.trajectory import PHASES

    for scenario, world, record, field in ball_runs:
        assert record.metadata["valid"] and record.metadata["object"] == "ball"
        assert record.metadata["rigid_min_clearance_m"] > 0
        result = evaluate_sphere(world, record, field)
        assert result["all_passed"], (scenario.name, result)
        assert result["gates"]["g24_max_depth_matches_layer1"]["status"] == "pass"
        q = evaluate_quantities(world, record, field, field.tables, Sphere.from_ball(scenario.ball), PHASES)
        for gate in ("g25_gap_mesh_matches_layer1", "g27_predicted_point_is_onset_point"):
            assert q["gates"][gate]["status"] == "pass", (scenario.name, gate, q["gates"][gate])


def test_g24_ball_centre_offset_is_caught(ball_runs, grid):
    """Detect a discrepancy in the ball centre between the world and the field."""
    scenario, world, record, field = ball_runs[CASE["reference_case"]]
    ball = Sphere.from_ball(scenario.ball)
    shifted = Sphere(ball.object_id, (ball.center[0], ball.center[1], ball.center[2] - CASE["fault_offset_m"]), ball.radius)
    bad = g24_max_depth_matches_layer1(record, compute_record(record, grid, shifted))
    assert bad["status"] == "fail" and bad["max_error_m"] > CASE["min_error_m"]
