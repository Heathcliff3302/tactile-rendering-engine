"""Layer 2 replay: a saved record reads back to what was computed, without re-simulating.

Includes the must-fail cases: a record with a dropped pixel, an altered aggregate,
a wrong schema or a pixel off the grid is refused or flagged.
"""

import json
import shutil

import numpy as np
import pytest

from contact_field.camera import FisheyeCamera
from contact_field.field import ContactFieldEngine
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace
from contact_field.replay import (ARRAYS, check_consistency, dense_depth_stack, load_record, load_world,
                                  replay_frame)
from contact_field.run import quat_to_matrix, run_scenario
from world.scenarios import PressProgram, PressScenario
from tre_config import param

CASE = param("tests.contact_field_replay")


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    grid = build_grid(FisheyeCamera().downsampled(param("geometry.grid.binning")))
    _, world_record, field = run_scenario(PressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["depth_m"])), grid)
    out = tmp_path_factory.mktemp("record")
    world_record.save(out)
    field.save(out)
    return out, grid, world_record, field


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_record_reads_back_bitwise(saved):
    out, _, _, field = saved
    back = load_record(out)
    for key in ARRAYS:
        np.testing.assert_array_equal(getattr(back, key), getattr(field, key), err_msg=key)
    assert back.metadata["episodes"] == field.metadata["episodes"]


def test_replayed_frame_equals_a_fresh_computation(saved):
    out, grid, world_record, _ = saved
    back, world = load_record(out), load_world(out)
    np.testing.assert_array_equal(world["t_s"], world_record.t_s)
    i = int(np.argmax(back.max_depth_m))
    f = replay_frame(back, i, world["t_s"])
    fresh = ContactFieldEngine(grid, HalfSpace()).compute(quat_to_matrix(world_record.fingertip_quat_wxyz[i]),
                                                          world_record.fingertip_pos_m[i])
    np.testing.assert_array_equal(f.mask, fresh.mask)
    np.testing.assert_allclose(f.depth_m, fresh.depth_m, rtol=0, atol=1e-9)
    np.testing.assert_allclose(f.normal_obj_world[f.mask], fresh.normal_obj_world, atol=1e-7)
    assert f.n_contact == fresh.n_contact and f.area_m2 == fresh.area_m2
    assert f.t_s == world_record.t_s[i]
    assert np.isnan(f.normal_obj_world[~f.mask]).all() and (f.patch_id[~f.mask] == 0).all()
    stack = dense_depth_stack(back)
    assert stack.shape == (back.area_m2.size, *grid.shape)
    np.testing.assert_array_equal(stack[i], f.depth_m)


def test_saved_record_is_self_consistent(saved):
    out, *_ = saved
    check = check_consistency(load_record(out), load_world(out))
    assert check["consistent"], check


def test_dropped_pixel_is_caught(saved, tmp_path):
    out = _copy(saved[0], tmp_path / "r")
    with np.load(out / "contact_field.npz") as z:
        arrays = {k: z[k] for k in z.files}
    keep = np.ones(arrays["frame"].size, bool)
    keep[arrays["frame"].size // 2] = False
    for k in ("frame", "pixel", "depth_m", "normal_obj_world", "vt_world_mps", "patch_id", "vn_mps"):
        arrays[k] = arrays[k][keep]
    np.savez_compressed(out / "contact_field.npz", **arrays)
    check = check_consistency(load_record(out), load_world(out))
    assert not check["consistent"] and check["n_contact_mismatch_frames"] == 1


def test_altered_aggregate_is_caught(saved, tmp_path):
    out = _copy(saved[0], tmp_path / "r")
    with np.load(out / "contact_field.npz") as z:
        arrays = {k: z[k] for k in z.files}
    arrays["area_m2"] = arrays["area_m2"] * np.where(np.arange(arrays["area_m2"].size) == CASE["frame"], CASE["scale"], 1.0)
    np.savez_compressed(out / "contact_field.npz", **arrays)
    check = check_consistency(load_record(out))
    assert not check["consistent"] and check["area_max_rel_error"] > CASE["min_area_error"]


def test_malformed_records_are_refused_at_load(saved, tmp_path):
    out = _copy(saved[0], tmp_path / "schema")
    meta = json.loads((out / "contact_field.json").read_text(encoding="utf-8"))
    meta["schema"] = "tre-contact-field/v0"
    (out / "contact_field.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_record(out)

    out = _copy(saved[0], tmp_path / "pixel")
    with np.load(out / "contact_field.npz") as z:
        arrays = {k: z[k] for k in z.files}
    arrays["pixel"] = arrays["pixel"].copy()
    arrays["pixel"][0] = CASE["invalid_index"]
    np.savez_compressed(out / "contact_field.npz", **arrays)
    with pytest.raises(ValueError, match="pixel"):
        load_record(out)
