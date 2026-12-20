"""G20 checks sphere curvature against its known radius. G21 compares mesh and
pixel fits in the same window and tests window sensitivity on an independent cap."""

import json

import numpy as np
import pytest
from scipy import ndimage

from contact_field.acceptance_quantities import THRESHOLDS_Q
from contact_field.camera import FisheyeCamera, camera_frame_body
from contact_field.curvature import (CURVATURE_PARAMS, fit_shape_operator, gel_curvature_map, patch_curvature,
                                     relative_curvature)
from contact_field.grid import build_grid
from contact_field.reference import principal_curvatures
from world.fingertip import PARTS, FingertipModel
from world.run import PressWorld
from world.scenarios import PressScenario

from test_contact_field import _uv_sphere, _write_stl
from tre_config import param

CASE = param("tests.l2_curvature")

R_SPHERE_MM = CASE["radius_mm"]


@pytest.fixture(scope="module")
def sphere_grid(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sphere")
    origin, basis = camera_frame_body()
    centre = origin + CASE["offset_mm"] * basis[:, 2]
    _write_stl(tmp / f"{PARTS['gel'][0]}.stl", _uv_sphere(centre, R_SPHERE_MM, n=CASE["segments"]))
    far = _uv_sphere(np.array(CASE["far_centre_mm"]), CASE["far_radius_mm"], n=CASE["far_segments"])
    for part in PARTS["rigid"]:
        _write_stl(tmp / f"{part}.stl", far)
    return build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")), FingertipModel(asset_dir=tmp), use_cache=False)


def _inner(grid, r_fit):
    """Pixels whose whole fit window is inside the view (eroded by window / spacing + 1)."""
    steps = int(np.ceil(r_fit / CASE["spacing_m"])) + 2
    return ndimage.binary_erosion(grid.valid, np.ones((3, 3)), iterations=steps, border_value=0)


def _sphere_errors(grid, radius_mm):
    cmap = gel_curvature_map(grid, use_cache=False)
    sel = _inner(grid, CURVATURE_PARAMS["r_fit_m"]) & (cmap["n_points"] > 0)
    k = cmap["kappa"][sel]
    truth = 1.0 / (radius_mm * 1e-3)
    return np.abs(k - truth).max() / truth, int(sel.sum())


def test_fit_recovers_an_exact_sphere_and_a_cylinder():
    rng = np.random.default_rng(CASE["seed"])
    R = CASE["radius_m"]
    th, ph = rng.uniform(0, CASE["max_angle"], CASE["samples"]), rng.uniform(0, 2 * np.pi, CASE["samples"])
    pts = R * np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    fit = fit_shape_operator(pts, np.array([0, 0, R]), np.array([0, 0, 1.0]), CASE["fit_radius_m"])
    np.testing.assert_allclose(fit.k, 1 / R, rtol=CASE["fit_rel"])                 # convex positive

    x = rng.uniform(-CASE["half_width_m"], CASE["half_width_m"], CASE["samples"])
    a = rng.uniform(-CASE["cylinder_angle"], CASE["cylinder_angle"], CASE["samples"])
    cyl = np.column_stack([x, CASE["cylinder_radius_m"] * np.sin(a), CASE["cylinder_radius_m"] * np.cos(a)])
    fit = fit_shape_operator(cyl, np.array([0, 0, CASE["cylinder_radius_m"]]), np.array([0, 0, 1.0]), CASE["fit_radius_m"])
    assert abs(fit.k[0]) < CASE["min_curvature_bound"]
    assert fit.k[1] == pytest.approx(CASE["expected_curvature"], rel=CASE["fit_rel"])
    assert abs(fit.dir1 @ [1, 0, 0]) > CASE["alignment"]
    # concave (inside of the sphere seen from its centre): negative
    fit = fit_shape_operator(pts, np.array([0, 0, R]), np.array([0, 0, -1.0]), CASE["fit_radius_m"])
    assert np.all(fit.k < 0)
    assert fit_shape_operator(pts[:5], pts[0], np.array([0, 0, 1.0]), None) is None   # too few points


def test_g20_synthetic_sphere_curvature(sphere_grid):
    rel, n = _sphere_errors(sphere_grid, R_SPHERE_MM)
    assert n > CASE["min_points"]
    assert rel <= THRESHOLDS_Q["g20_sphere_kappa_rel"], rel


def test_g20_wrong_radius_is_caught(sphere_grid):
    """The sphere check must reject an incorrect reference radius."""
    rel, _ = _sphere_errors(sphere_grid, CASE["wrong_radius_mm"])
    assert rel > THRESHOLDS_Q["g20_sphere_kappa_rel"]


def _support(angle):
    world = PressWorld(PressScenario(angle))
    return world.support_body, world.R


def test_g21_pixel_fit_matches_mesh_vertex_fit_and_the_window_matters():
    grid = build_grid(FisheyeCamera())
    idx, P, N, _ = grid.flat()
    fingertip = FingertipModel()
    V = fingertip.vertices_m("gel")
    r = CURVATURE_PARAMS["r_fit_m"]
    for angle in CASE["angles_deg"]:
        s, R = _support(angle)
        i = int(np.argmin(np.linalg.norm(P - s, axis=1)))
        pix = fit_shape_operator(P, P[i], N[i], r)
        # mesh vertices, same window, same normal: rotate so the gel normal is -z_world
        k1, k2, n = principal_curvatures(V @ R.T, np.array([0, 0, 1.0]), radius=r)
        # fitted with the plate normal (+z) at the lowest vertex: the gel lies above the tangent

        assert k1 > 0 and k2 > 0, (angle, k1, k2)
        mesh = np.array([k1, k2])
        rel = np.abs(pix.k - mesh) / np.abs(mesh)
        assert rel.max() <= THRESHOLDS_Q["g21_methods_rel"], (angle, pix.k, mesh)
    # A sphere has no intrinsic window dependence. Use a known quartic cap as the

    axis = slice(CASE["lower_extent"], CASE["upper_extent"], CASE["stride"])
    x, y = np.mgrid[axis, axis]
    r2 = x*x + y*y
    P = np.column_stack((x.ravel(), y.ravel(), (CASE["quadratic"]*r2-CASE["quartic"]*r2**2).ravel())) * 1e-3
    i = np.argmin(np.linalg.norm(P, axis=1))
    N = np.tile([0., 0., 1.], (len(P), 1))
    small = fit_shape_operator(P, P[i], N[i], CASE["small_window_m"])
    large = fit_shape_operator(P, P[i], N[i], CASE["large_window_m"])
    assert (np.abs(small.k - large.k) / np.abs(large.k)).max() > THRESHOLDS_Q["g21_methods_rel"]


def test_curvature_map_is_cached_and_reports_its_window():
    grid = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")))
    a = gel_curvature_map(grid)
    b = gel_curvature_map(grid)
    np.testing.assert_array_equal(a["kappa"], b["kappa"])
    assert float(a["r_fit_m"]) == CURVATURE_PARAMS["r_fit_m"]
    good = a["n_points"] >= CURVATURE_PARAMS["min_points"]
    assert good.sum() > CASE["min_valid_fraction"] * grid.valid.sum()
    bad = ~good & grid.valid
    assert np.all(np.isnan(a["kappa"][bad]))


def test_curvature_cache_from_another_algorithm_is_refused(tmp_path, monkeypatch):
    import contact_field.curvature as curv
    grid = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")))
    monkeypatch.setattr(curv, "CACHE_DIR", tmp_path)
    out = gel_curvature_map(grid)
    path = curv._map_cache_path(grid, CURVATURE_PARAMS["r_fit_m"], CURVATURE_PARAMS["min_points"])
    assert path.parent == tmp_path and str(out["algo"]) == curv.CURVATURE_ALGO
    np.savez_compressed(path, **{**out, "algo": np.str_("quadric-v0-forged")})
    with pytest.raises(ValueError, match="algorithm"):
        gel_curvature_map(grid)


def test_relative_curvature_plate_and_patch_fit():
    t1, t2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    gel = 1 / CASE["radius_m"] * (np.outer(t1, t1) + np.outer(t2, t2))
    flat = relative_curvature(gel, np.zeros((3, 3)), t1, t2)
    assert flat.r_eq_m == pytest.approx(CASE["radius_m"], rel=1e-12)
    concave = relative_curvature(gel, -2 * gel, t1, t2)
    assert concave.r_eq_m is None
    # patch fit uses the patch as its window
    rng = np.random.default_rng(CASE["patch_seed"])
    R = CASE["radius_m"]
    th, ph = rng.uniform(0, CASE["patch_angle"], CASE["patch_samples"]), rng.uniform(0, 2 * np.pi, CASE["patch_samples"])
    pts = R * np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    fit = patch_curvature(pts, pts / R, np.array([0, 0, R]))
    np.testing.assert_allclose(fit.k, 1 / R, rtol=CASE["fit_rel"])
    assert fit.window_m == pytest.approx(R * np.sin(CASE["patch_angle"]), rel=CASE["patch_rel"])
