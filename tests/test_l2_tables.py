"""S8 output v2: frame / patch tables, embedded grid, load-time checks (G32)."""

import contextlib
import io
import shutil

import numpy as np
import pytest

import contact_field.replay as replay
from contact_field.acceptance import evaluate
from contact_field.field import SCHEMA
from contact_field.replay import check_consistency, load_record, load_world, replay_frame
from contact_field.run import default_grid, run_scenario
from contact_field.summary import QUALITY, frame_columns, patch_columns
from world.scenarios import PressProgram, PressScenario
from tre_config import param

CASE = param("tests.l2_tables")

@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    grid = default_grid(param("geometry.grid.binning"))
    world, record, field = run_scenario(PressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["depth_m"])), grid)
    field.metadata["acceptance"] = evaluate(world, record, field)
    out = tmp_path_factory.mktemp("v2") / "sample"
    record.save(out)
    field.save(out)
    return out, field


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_v2_round_trip_embeds_the_grid_and_needs_no_cache(saved, tmp_path, monkeypatch):
    out, field = saved
    monkeypatch.setattr(replay, "CACHE_DIR", tmp_path / "empty")          # no grid cache available
    back = load_record(out)
    assert back.metadata["schema"] == SCHEMA == "tre-contact-field/v2"
    np.testing.assert_array_equal(back.grid.points_m, field.grid.points_m)
    np.testing.assert_array_equal(back.vn_mps, field.vn_mps)
    for key in ("frames", "patches"):
        for c, v in field.tables[key].items():
            got = back.tables[key][c]
            if v.dtype == object:
                assert list(got) == list(v), c
            else:
                np.testing.assert_array_equal(np.asarray(got, float), np.asarray(v, float), err_msg=c)
    assert check_consistency(back, load_world(out))["consistent"]


def test_replay_matches_stored_values_and_the_quantities_follow(saved):
    out, _ = saved
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert replay._summary(out, CASE["hold_frame"])
    lines = buf.getvalue().splitlines()
    field = load_record(out)
    assert "consistent True" in lines[0] and f"frames {len(field.n_contact)} " in lines[0]
    assert f"peak area {field.area_m2.max()*1e6:7.2f} mm2" in lines[0]
    index = CASE["hold_frame"]
    assert f"frame {index} " in lines[1] and f"n_contact {field.n_contact[index]} " in lines[1]
    q = replay_frame(load_record(out), CASE["hold_frame"]).quantities
    assert q["state"] == "holding" and abs(q["vn_mps"]) <= CASE["min_speed_tol"]
    assert q["indentation_nominal_m"] == pytest.approx(CASE["depth_m"], abs=1e-9)
    expected = CASE["depth_m"] * 1e3
    assert "state holding" in lines[2] and f"indentation_nominal {expected:.3f} mm" in lines[2]


def test_null_semantics_and_quality_coverage(saved):
    out, field = saved
    fr = load_record(out).tables["frames"]
    contact = np.asarray(fr["contact_visible"], bool)
    assert contact.any() and (~contact).any()
    assert np.all(np.isnan(fr["contact_point_x_w"][~contact])) and np.all(np.isfinite(fr["contact_point_x_w"][contact]))
    assert np.all(fr["indentation_nominal_m"][~contact] == 0.0)
    assert np.all(fr["area_gel_m2"][~contact] == 0.0)
    assert all(fr["tangential_state"][i] is None for i in np.flatnonzero(~contact))
    keys = sorted(QUALITY, key=len, reverse=True)
    for c in frame_columns() + patch_columns():
        if c in ("u_min", "u_max", "v_min", "v_max", "patch_id", "patch_state", "patch_tangential_state",
                 "kappa_gel_window_m", "kappa_gel_patch_window_m"):
            continue
        assert any(c == k or c.startswith(k + "_") or c.startswith(k) for k in keys), c
    for k in ("physical_contact_area_m2", "force", "pressure", "penetration_m"):
        assert QUALITY[k]["status"] == "unavailable"
    assert all(q["status"] != "measured" for q in QUALITY.values())


def _rewrite(out, key, mutate):
    with np.load(out / "contact_field.npz") as z:
        arrays = {k: z[k] for k in z.files}
    arrays[key] = arrays[key].copy()
    mutate(arrays[key])
    np.savez_compressed(out / "contact_field.npz", **arrays)


def test_g32_corrupt_tables_are_refused_at_load(saved, tmp_path):
    src, _ = saved
    with np.load(src / "contact_field.npz") as z:
        free = int(np.flatnonzero(~z["f_contact_visible"])[0])
        hit = int(np.flatnonzero(z["f_contact_visible"])[0])

    out = _copy(src, tmp_path / "zero_normal")
    _rewrite(out, "f_normal_contact_x", lambda a: a.__setitem__(free, 0.0))
    with pytest.raises(ValueError, match="no-contact row"):
        load_record(out)

    out = _copy(src, tmp_path / "csv")                                      # CSV differs from the npz
    path = out / "contact_frames.csv"
    rows = path.read_text(encoding="utf-8").splitlines()
    cols = rows[0].split(",")
    cells = rows[hit + 1].split(",")
    cells[cols.index("footprint_m2")] = repr(float(cells[cols.index("footprint_m2")]) * CASE["area_scale"])
    rows[hit + 1] = ",".join(cells)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the npz"):
        load_record(out)

    out = _copy(src, tmp_path / "basis")                                    # tangent basis not orthogonal
    _rewrite(out, "f_t1_x", lambda a: a.__setitem__(hit, a[hit] + CASE["basis_error"]))
    with pytest.raises(ValueError, match="tangent basis"):
        load_record(out)


def test_frame_and_patch_tables_agree_on_single_patch_runs(saved):
    _, field = saved
    fr, pt = field.tables["frames"], field.tables["patches"]
    assert len(pt["frame"]) == int(np.sum(fr["contact_visible"]))          # one patch per contact frame
    rows = pt["frame"].astype(int)
    for c in ("contact_point_x_w", "vn_mps", "r_eq_m", "ellipse_a_m"):
        np.testing.assert_array_equal(pt[c], fr[c][rows], err_msg=c)
    assert set(np.unique(pt["patch_id"]).astype(int)) == {1}
