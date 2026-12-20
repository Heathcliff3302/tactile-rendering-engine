"""Layer 2 (contact field) checks that need more than one run, plus unit checks.

Per-run gates are in ``contact_field/acceptance.py`` and are exercised here on the
classic matrix.
"""

import struct

import numpy as np
import pytest

from contact_field.acceptance import THRESHOLDS, evaluate
from contact_field.camera import FisheyeCamera, camera_frame_body
from contact_field.field import ContactFieldEngine, FieldFrame, PatchTracker
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace
from contact_field.reference import clipped_area, sphere_cap
from contact_field.run import compute_record, quat_to_matrix, run_scenario
from world.fingertip import PARTS, FingertipModel
from world.run import PressWorld
from world.scenarios import PressProgram, PressScenario, classic_matrix
from tre_config import param

CASE = param("tests.contact_field")

RESOLUTION_REL = CASE["resolution_rel"]          # binned vs full
SPHERE_REL = CASE["sphere_rel"]              # grid vs closed form on a synthetic sphere


@pytest.fixture(scope="module")
def grids():
    camera = FisheyeCamera()
    return build_grid(camera.downsampled(param("geometry.grid.binning"))), build_grid(camera)


def test_camera_reprojects_and_matches_spec_fov():
    cam = FisheyeCamera()
    u, v = np.meshgrid(np.arange(0, CASE["width"], CASE["stride_px"]), np.arange(0, CASE["height"], CASE["stride_px"]))
    np.testing.assert_allclose(cam.project(cam.rays(u, v)), np.stack([u, v], -1), atol=1e-9)
    edge = cam.rays(np.array(CASE["edge_u"]), np.array(CASE["edge_v"]))
    hfov = np.degrees(np.arctan2(np.hypot(edge[:, 0], edge[:, 1]), edge[:, 2])).sum()
    assert hfov == pytest.approx(np.degrees(CASE["fov_rad"]), abs=1e-9)


def test_binned_camera_sees_the_same_rays():
    cam, half = FisheyeCamera(), FisheyeCamera().downsampled(param("geometry.grid.binning"))

    np.testing.assert_allclose(half.rays(np.array(CASE["binned_u"]), np.array(CASE["binned_v"])),
                               cam.rays(np.array(CASE["full_u"]), np.array(CASE["full_v"])), atol=1e-12)


def test_grid_points_are_on_the_optical_side_and_finite(grids):
    for grid in grids:
        assert grid.n_valid > CASE["min_valid"] * grid.valid.size
        idx, p, n, a = grid.flat()
        assert np.all(a > 0) and np.allclose(np.linalg.norm(n, axis=1), 1.0)
        origin, basis = camera_frame_body()
        assert np.all((p * 1e3 - origin) @ basis[:, 2] > 0)        # in front of the lens


def test_visible_area_and_contact_area_are_resolution_independent(grids):
    coarse, fine = grids
    assert coarse.meta["visible_area_m2"] == pytest.approx(fine.meta["visible_area_m2"], rel=RESOLUTION_REL)
    world = PressWorld(PressScenario(CASE["angle_deg"]))
    for depth in CASE["depths_m"]:
        t = world.body_position(-depth)
        a = ContactFieldEngine(coarse, HalfSpace()).compute(world.R, t)
        b = ContactFieldEngine(fine, HalfSpace()).compute(world.R, t)
        assert a.area_m2 == pytest.approx(b.area_m2, rel=RESOLUTION_REL)
        assert a.footprint_m2 == pytest.approx(b.footprint_m2, rel=RESOLUTION_REL)
        assert a.max_depth_m == pytest.approx(b.max_depth_m, abs=THRESHOLDS["max_depth_error_m"])


def _write_stl(path, triangles):
    with open(path, "wb") as handle:
        handle.write(b" " * 80 + struct.pack("<I", len(triangles)))
        for tri in triangles:
            handle.write(struct.pack("<12fH", 0, 0, 0, *tri.ravel(), 0))


def _uv_sphere(centre, radius, n=CASE["segments"]):
    """Fine UV sphere, poles on the x axis so the cap around the optical axis is regular."""
    theta = np.linspace(0, np.pi, n + 1)
    phi = np.linspace(0, 2 * np.pi, 2 * n + 1)
    T, P = np.meshgrid(theta, phi, indexing="ij")
    pts = np.stack([np.cos(T), np.sin(T) * np.cos(P), np.sin(T) * np.sin(P)], -1) * radius + centre
    a, b, c, d = pts[:-1, :-1], pts[1:, :-1], pts[1:, 1:], pts[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)])


def test_grid_reproduces_sphere_cap_closed_form(tmp_path):
    """Replace the gel by an exact sphere around the lens; compare with 2 pi R d and pi (2 R d - d^2)."""
    origin, basis = camera_frame_body()
    axis, radius_mm = basis[:, 2], CASE["radius_mm"]
    centre = origin + CASE["axial_offset_mm"] * axis
    _write_stl(tmp_path / f"{PARTS['gel'][0]}.stl", _uv_sphere(centre, radius_mm))
    far = _uv_sphere(np.array(CASE["far_centre_mm"]), CASE["far_radius_mm"], n=CASE["far_segments"])
    for part in PARTS["rigid"]:
        _write_stl(tmp_path / f"{part}.stl", far)
    grid = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")),
                      FingertipModel(asset_dir=tmp_path), use_cache=False)
    R, mm = np.eye(3), 1e-3
    for depth_mm in CASE["depths_mm"]:
        point = (centre + (radius_mm - depth_mm) * axis) * mm
        plane = HalfSpace(point=tuple(point), normal_vec=tuple(-axis))
        f = ContactFieldEngine(grid, plane).compute(R, np.zeros(3))
        cap, foot = sphere_cap(radius_mm * mm, depth_mm * mm)
        assert not f.touches_view_edge
        assert f.max_depth_m == pytest.approx(depth_mm * mm, abs=THRESHOLDS["max_depth_error_m"])
        assert f.area_m2 == pytest.approx(cap, rel=SPHERE_REL)
        assert f.footprint_m2 == pytest.approx(foot, rel=SPHERE_REL)


def test_mesh_clipping_reference_on_a_known_triangle():
    tri = np.array(CASE["triangle"])
    full = 0.5 * np.linalg.norm(np.cross(tri[0, 1] - tri[0, 0], tri[0, 2] - tri[0, 0]))
    assert clipped_area(tri, np.array([0, 0, 1.0])) == pytest.approx(full / 4)
    assert clipped_area(tri, np.array([0, 0, -1.0])) == pytest.approx(3 * full / 4)


@pytest.mark.parametrize("scenario", classic_matrix(), ids=lambda s: s.name)
def test_classic_matrix_passes_every_applicable_gate(grids, scenario):
    world, world_record, field = run_scenario(scenario, grids[0])
    result = evaluate(world, world_record, field)
    failed = {k: v for k, v in result["gates"].items() if v["status"] == "fail"}
    assert not failed, failed


def test_field_is_deterministic(grids):
    scenario = PressScenario(CASE["tilt_deg"], PressProgram(depth_m=CASE["depth_m"]))
    _, rec_a, a = run_scenario(scenario, grids[0])
    b = compute_record(rec_a, grids[0])
    for key in ("frame", "pixel", "depth_m", "patch_id", "area_m2", "max_depth_m"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


def test_tracker_keeps_ids_and_splits():
    tracker = PatchTracker()
    H, W = CASE["patch_size"]
    area = np.ones((H, W))

    def frame(mask):
        from scipy import ndimage
        labels, _ = ndimage.label(mask)
        return FieldFrame(mask.astype(float), mask, np.zeros((0, 3)), np.zeros((0, 3)), labels,
                          0.0, 0.0, float(mask.any()), np.zeros(3), False, int(mask.sum()))

    one = np.zeros((H, W), bool); one[1:5, 1:5] = True
    ids0 = tracker.update(0, frame(one), area)
    ids1 = tracker.update(1, frame(one), area)
    assert set(np.unique(ids0)) == set(np.unique(ids1)) == {0, 1}
    split = np.zeros((H, W), bool); split[1:5, 1] = True; split[1:5, 4] = True
    ids2 = tracker.update(2, frame(split), area)
    assert set(np.unique(ids2)) == {0, 1, 2}                       # one keeps the id, one is new
    tracker.update(3, frame(np.zeros((H, W), bool)), area)
    episodes = tracker.finish()
    assert [(p.patch_id, p.first_frame, p.last_frame) for p in episodes] == [(1, 0, 2), (2, 2, 2)]


def test_quaternion_matrix_round_trip():
    from world.fingertip import quat_from_matrix, rot_x
    R = rot_x(CASE["rotation_a"]) @ rot_x(CASE["rotation_b"])
    np.testing.assert_allclose(quat_to_matrix(quat_from_matrix(R)), R, atol=1e-12)
