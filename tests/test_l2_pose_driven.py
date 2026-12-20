"""S10 pose-driven layers 1/2 (P7) and pixel <-> surface round trip (P6); gates G35, G36."""

import numpy as np
import pytest

from contact_field.acceptance_quantities import THRESHOLDS_Q, g35_pose_stream
from contact_field.camera import FisheyeCamera
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace
from contact_field.points import surface_to_uv, uv_to_surface
from contact_field.run import compute_record, default_grid, main, run_scenario
from world.fingertip import quat_from_matrix
from world.pose_driven import bench_to_world, load_world_record, world_record_from_pose_stream
from world.run import PressWorld
from world.scenarios import PressProgram, PressScenario
from tre_config import param

CASE = param("tests.l2_pose_driven")


def _bench_stream(seed=CASE["seed"]):
    """A press with irregular sample times. Positions are in millimetres with positive Z down."""

    world = PressWorld(PressScenario(CASE["angle_deg"]))
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(CASE["min_interval_s"], CASE["max_interval_s"], CASE["samples"]))
    gap = CASE["initial_gap_m"] - CASE["speed_mps"] * (t - t[0])
    gap = np.maximum(gap, -CASE["depth_m"])
    pos_world = np.array([world.body_position(g) for g in gap])
    bench_mm = pos_world * 1e3 * np.array([1.0, 1.0, -1.0])          # Z down positive
    quat = np.tile(quat_from_matrix(world.R), (len(t), 1))
    return world, t, bench_mm, quat, gap


@pytest.fixture(scope="module")
def grid():
    return default_grid(param("geometry.grid.binning"))


def test_g35_pose_stream_keeps_timestamps_and_onset(grid):
    world, t, bench_mm, quat, gap = _bench_stream()
    rec = world_record_from_pose_stream(t, bench_to_world(bench_mm), quat, HalfSpace(), world.fingertip)
    np.testing.assert_allclose(rec.commanded_gap_m, gap, atol=1e-9)
    assert rec.metadata["valid"] and np.all(rec.phase == -1)
    field = compute_record(rec, grid, HalfSpace(), gel_vertices_body=world.fingertip.vertices_m("gel"))
    result = g35_pose_stream(t, rec, field, expected_onset=int(np.flatnonzero(gap < 0)[0]))
    assert result["status"] == "pass", result


def test_g35_resampling_is_detected(grid):
    """Resampling must invalidate the original frame times."""
    world, t, bench_mm, quat, _ = _bench_stream()
    t_resampled = np.arange(t[0], t[-1], CASE["wrong_interval_s"])
    pos = np.column_stack([np.interp(t_resampled, t, c) for c in bench_to_world(bench_mm).T])
    rec = world_record_from_pose_stream(t_resampled, pos, np.tile(quat[0], (len(t_resampled), 1)), HalfSpace(), world.fingertip)
    field = compute_record(rec, grid, HalfSpace(), gel_vertices_body=world.fingertip.vertices_m("gel"))
    assert g35_pose_stream(t, rec, field)["status"] == "fail"


def test_g35_bench_z_sign_not_converted_fails(grid):
    """Must-fail: bench Z (down positive) used as world z: the press goes the wrong way."""
    world, t, bench_mm, quat, _ = _bench_stream()
    gap = _bench_stream()[4]                                           # the true (converted) gap
    rec = world_record_from_pose_stream(t, bench_mm * 1e-3, quat, HalfSpace(), world.fingertip)
    field = compute_record(rec, grid, HalfSpace(), gel_vertices_body=world.fingertip.vertices_m("gel"))
    bad = g35_pose_stream(t, rec, field, expected_onset=int(np.flatnonzero(gap < 0)[0]))
    assert bad["status"] == "fail" and bad["onsets"] == [0]          # in contact from the first sample
    assert not rec.metadata["valid"]                                   # and the fixture passes through the plate
    assert g35_pose_stream(t, rec, field)["status"] == "fail"         # also without a bench contact frame


def test_g35_without_a_bench_contact_frame_reports_the_external_check_as_na(grid):
    world, t, bench_mm, quat, _ = _bench_stream()
    rec = world_record_from_pose_stream(t, bench_to_world(bench_mm), quat, HalfSpace(), world.fingertip)
    field = compute_record(rec, grid, HalfSpace(), gel_vertices_body=world.fingertip.vertices_m("gel"))
    result = g35_pose_stream(t, rec, field)
    assert result["status"] == "pass" and result["external_onset"]["status"] == "n/a"


def test_g36_pixel_surface_round_trip_and_half_pixel_offset_fails(grid):
    rng = np.random.default_rng(CASE["seed"])
    for g in (grid, build_grid(FisheyeCamera())):
        uv = np.column_stack([rng.uniform(*CASE["u_range_px"], CASE["pixel_samples"]),
                              rng.uniform(*CASE["v_range_px"], CASE["pixel_samples"])])
        p = uv_to_surface(g, uv)
        ok = np.isfinite(p).all(1)
        assert ok.sum() > CASE["min_hits"]
        err = np.abs(surface_to_uv(p[ok]) - uv[ok]).max()
        assert err <= THRESHOLDS_Q["g19_uv_roundtrip_px"], err
        bad = np.abs(surface_to_uv(p[ok]) + 0.5 - uv[ok]).max()
        assert bad > THRESHOLDS_Q["g19_uv_roundtrip_px"]


def test_from_world_reruns_layer2_on_a_saved_layer1_record(grid, tmp_path):
    world, record, field = run_scenario(PressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["depth_m"])), grid)
    record.save(tmp_path)
    back = load_world_record(tmp_path)
    np.testing.assert_array_equal(back.fingertip_pos_m, record.fingertip_pos_m)
    assert main(["--from-world", str(tmp_path)]) == 0
    assert main(["--from-world", str(tmp_path)]) == 1                 # refuses to overwrite a record
    assert main(["--from-world", str(tmp_path), "--overwrite"]) == 0
    from contact_field.replay import load_record
    rec2 = load_record(tmp_path)
    np.testing.assert_array_equal(rec2.pixel, field.pixel)
    np.testing.assert_array_equal(rec2.depth_m, field.depth_m)
