"""Contact point and region checks, G16 through G19."""

import numpy as np
import pytest

from contact_field.acceptance_quantities import (THRESHOLDS_Q, g16_contact_point_on_object, g17_deepest_is_support,
                                                 local_spacing_m)
from contact_field.camera import FisheyeCamera, camera_frame_body
from contact_field.field import ContactFieldEngine
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace
from contact_field.points import (FULL_CAMERA, area_centroid, body_to_uv, contact_point, deepest_point,
                                  depth_weighted_centroid, project_to_object, region_ellipse, tangent_basis,
                                  to_full_res_uv)
from contact_field.run import default_grid, run_scenario
from world.fingertip import PARTS, FingertipModel
from world.scenarios import classic_matrix

from test_contact_field import _uv_sphere, _write_stl
from tre_config import param

CASE = param("tests.l2_points")


@pytest.fixture(scope="module")
def grid():
    return default_grid(param("geometry.grid.binning"))


@pytest.fixture(scope="module")
def matrix_runs(grid):
    out, fingertip = [], None
    for scenario in classic_matrix():
        world, record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        out.append((scenario, world, record, field))
    return out


def test_point_definitions_on_a_toy_set():
    x = np.array(CASE["points_m"])
    w = np.array(CASE["weights"])
    d = -x[:, 2]
    p, row = deepest_point(x, d, order=np.array(CASE["order"]))
    assert row == 1 and np.allclose(p, x[1])                             # tie -> smallest flat index
    np.testing.assert_allclose(area_centroid(x, w), CASE["centroid_m"])
    np.testing.assert_allclose(depth_weighted_centroid(x, w, d), (x * (w * d)[:, None]).sum(0) / (w * d).sum())
    pc = contact_point(x, w, d, HalfSpace())
    assert pc[2] == pytest.approx(0.0, abs=1e-18)
    np.testing.assert_allclose(project_to_object(x, HalfSpace())[:, 2], 0, atol=1e-18)


def test_tangent_basis_is_orthonormal_and_follows_the_finger():
    from world.fingertip import rot_x
    for angle in CASE["angles_deg"]:
        R = rot_x(np.radians(angle))
        n = np.array([0, 0, 1.0])
        t1, t2 = tangent_basis(n, R)
        B = np.column_stack([t1, t2, n])
        np.testing.assert_allclose(B.T @ B, np.eye(3), atol=1e-12)
        assert t1 @ (R @ np.array([1.0, 0, 0])) > CASE["axis_cosine"]                  # lateral axis


def test_ellipse_of_a_uniform_disc_and_a_uniform_ellipse():
    rng = np.random.default_rng(CASE["seed"])
    pts = rng.uniform(-1, 1, (CASE["samples"], 2))
    for a, b in CASE["radii_m"]:
        q = pts[(pts[:, 0] ** 2 + pts[:, 1] ** 2) <= 1] * [a, b]
        x = np.column_stack([q, np.zeros(len(q))])
        w = np.full(len(q), np.pi * a * b / len(q))
        e = region_ellipse(x, w, HalfSpace(), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        assert e.a_m == pytest.approx(a, rel=CASE["axis_rel"]) and e.b_m == pytest.approx(b, rel=CASE["axis_rel"])
        assert e.a_eq_m == pytest.approx(np.sqrt(a * b), rel=1e-9)
        if a != b:
            assert abs(e.angle_deg) < CASE["max_angle_deg"]


def test_g19_pixel_round_trip_and_missing_half_pixel_is_caught(grid):
    idx, p_body, _, _ = grid.flat()
    uv_index = to_full_res_uv(grid, idx)
    uv_proj = body_to_uv(p_body)
    err = np.abs(uv_index - uv_proj).max()
    assert err <= THRESHOLDS_Q["g19_uv_roundtrip_px"], err
    # full-res grid: identity mapping
    full = build_grid(FisheyeCamera())
    idx_f, p_f, _, _ = full.flat()
    assert np.abs(to_full_res_uv(full, idx_f) - body_to_uv(p_f)).max() <= THRESHOLDS_Q["g19_uv_roundtrip_px"]

    _, width = grid.shape
    v_b, u_b = np.divmod(idx, width)
    binning = param("geometry.grid.binning")
    naive = np.stack([u_b * binning, v_b * binning], -1)
    assert np.abs(naive - uv_proj).max() > CASE["min_offset_px"]


def test_g16_contact_point_lies_on_the_plate(matrix_runs):
    for scenario, world, record, field in matrix_runs:
        result = g16_contact_point_on_object(record, field)
        assert result["status"] == "pass", (scenario.name, result)


def test_g16_without_projection_fails(matrix_runs):
    _, _, record, field = matrix_runs[CASE["flat_case"]]
    bad = g16_contact_point_on_object(record, field, project=False)
    assert bad["status"] == "fail" and bad["max_abs_phi_m"] > CASE["min_distance_m"]


def test_g17_deepest_pixel_is_the_layer1_support_point(matrix_runs):
    for scenario, world, record, field in matrix_runs:
        result = g17_deepest_is_support(world, record, field)
        assert result["status"] == "pass", (scenario.name, result)


def test_g17_with_the_wrong_support_point_fails(matrix_runs):
    _, world0, record0, field0 = matrix_runs[CASE["flat_case"]]
    _, world_tilted, _, _ = matrix_runs[CASE["tilted_case"]]
    bad = g17_deepest_is_support(world0, record0, field0, support_body=world_tilted.support_body)
    assert bad["status"] == "fail" and bad["max_nearest_m"] > CASE["min_nearest_m"] and bad["max_depth_gap_m"] > CASE["min_gap_m"]


def test_g18_synthetic_sphere_points_on_axis_follow_a_shift_and_are_round(tmp_path):
    origin, basis = camera_frame_body()
    axis, radius_mm = basis[:, 2], CASE["radius_mm"]
    centre = origin + CASE["offset_mm"] * axis
    _write_stl(tmp_path / f"{PARTS['gel'][0]}.stl", _uv_sphere(centre, radius_mm))
    far = _uv_sphere(np.array(CASE["far_centre_mm"]), CASE["far_radius_mm"], n=CASE["far_segments"])
    for part in PARTS["rigid"]:
        _write_stl(tmp_path / f"{part}.stl", far)
    g = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")),
                      FingertipModel(asset_dir=tmp_path), use_cache=False)
    idx, p_body, n_body, a = g.flat()
    mm, R = 1e-3, np.eye(3)
    t1 = basis[:, 0]
    tol = THRESHOLDS_Q["g18_axis_m"]
    for depth_mm in CASE["depths_mm"]:
        apex = (centre + radius_mm * axis) * mm
        plane = HalfSpace(point=tuple(apex - depth_mm * mm * axis), normal_vec=tuple(-axis))
        for shift_mm in CASE["shifts_mm"]:
            t = shift_mm * mm * t1
            x = p_body @ R.T + t
            d = np.maximum(0, -plane.signed_distance(x))
            hit = d > 0
            n_o = plane.normal(x[hit])
            w = a[hit] * np.abs(np.einsum("ij,ij->i", n_body[hit], n_o))
            on_axis = apex + t                                     # axis line through the shifted apex
            def dist(p):
                r = p - on_axis
                return np.linalg.norm(r - (r @ axis) * axis)
            deep, row = deepest_point(x[hit], d[hit], idx[hit])
            deep_limit = THRESHOLDS_Q["g17_k_spacing"] * local_spacing_m(g, idx[hit][row])
            centroids = [area_centroid(x[hit], w), depth_weighted_centroid(x[hit], w, d[hit])]
            assert max(dist(p) for p in centroids) <= tol, (depth_mm, shift_mm, [dist(p) for p in centroids])
            assert dist(deep) <= deep_limit, (depth_mm, shift_mm, dist(deep), deep_limit)
            e = region_ellipse(x[hit], w, plane, t1, np.cross(-axis, t1))
            assert abs(e.a_m / e.b_m - 1) <= THRESHOLDS_Q["g18_ellipse_ratio"], (e.a_m, e.b_m)
            if shift_mm:
                # must-fail: judge the shifted run against the unshifted axis
                def dist0(p):
                    r = p - apex
                    return np.linalg.norm(r - (r @ axis) * axis)
                assert dist0(centroids[1]) > tol
                assert dist0(deep) > deep_limit
