"""Session wire, observation boundaries and independent-clock replay."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tre_session import import_session, load_session, pose_segments, replay_segments


ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "pose": "t_s,x_m,y_m,z_m,qw,qx,qy,qz,valid",
    "force": "t_s,fx_n,fy_n,fz_n,valid",
    "points": "t_s,point_id,dx_m,dy_m,observed,reference_id",
}


@pytest.fixture
def case():
    source = os.environ.get("TRE_SESSION_TEST")
    if not source:
        pytest.skip("Set TRE_SESSION_TEST to an external synthetic session test case")
    path = Path(source)
    assert path.is_absolute() and not path.resolve().is_relative_to(ROOT)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["manifest"]["source"] == "synthetic"
    return data


def write_case(folder, case):
    folder.mkdir()
    path = folder / "manifest.json"
    path.write_text(json.dumps(case["manifest"]), encoding="utf-8")
    for stream, header in HEADERS.items():
        if stream not in case:
            continue
        with (folder / f"{stream}.csv").open("w", encoding="utf-8", newline="") as file:
            file.write(header + "\n")
            csv.writer(file).writerows(case[stream])
    return path


def acquire(tmp_path, case):
    manifest = write_case(tmp_path / "input", case)
    out = tmp_path / "output"
    summary = import_session(manifest, out)
    report, arrays = load_session(out)
    assert summary == report
    return report, arrays


@pytest.mark.parametrize("content", ['[]', '{}', '{"schema":null,"schema":null}', '{"clock":NaN}'])
def test_invalid_manifest_leaves_no_output(tmp_path, content):
    source = tmp_path / "manifest.json"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        import_session(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_repository_output_is_refused_before_loading_data(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        import_session(tmp_path / "manifest.json", ROOT / tmp_path.name)


def test_cli_import_without_profile_and_no_overwrite(case, tmp_path, monkeypatch):
    monkeypatch.delenv("TRE_PROFILE", raising=False)
    monkeypatch.delenv("TRE_SESSION_TEST")
    manifest = write_case(tmp_path / "input", case)
    out = tmp_path / "output"
    cmd = [sys.executable, "-B", "-m", "tre_session", str(manifest), "--out", str(out)]
    run = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    report, a = load_session(out)
    assert report == json.loads(run.stdout)
    assert report["input_sha256"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in manifest.parent.iterdir()}
    for key in ("source", "session_id", "program_id", "clocks", "max_gap_s", "hold"):
        assert report[key] == case["manifest"][key]
    assert report["eligible_hold"] is True
    for key in ("hold_start_s", "hold_end_s"):
        assert report[key] == case[key]
    for name, column in (("pose", "pose_t_s"), ("force", "t_s"), ("points", "point_t_s")):
        clock = report["clocks"][name]
        raw = np.array([row[0] for row in case[name]])
        np.testing.assert_array_equal(a[column], raw * clock["scale"] + clock["offset_s"])
    assert subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode != 0
    assert load_session(out)[0] == report


def test_direct_readings_and_spherical_interpolation(tmp_path, case):
    report, a = acquire(tmp_path, case)
    np.testing.assert_array_equal(a["pose_pos_m"], np.array(case["pose"])[:, 1:4])
    np.testing.assert_array_equal(a["pose_quat_wxyz"], np.array(case["pose"])[:, 4:8])
    outside = (a["t_s"] < a["pose_t_s"][0]) | (a["t_s"] > a["pose_t_s"][-1])
    assert outside.any() and np.isnan(a["pos_m"][outside]).all()
    np.testing.assert_array_equal(a["pose_valid"], ~outside)
    np.testing.assert_array_equal(a["pair_valid"], a["pose_valid"] & a["force_valid"])
    for i, (_, fx, fy, fz, valid) in enumerate(case["force"]):
        assert a["force_valid"][i] == bool(valid)
        if valid:
            assert a["fz_n"][i] == fz
        else:
            assert np.isnan(a["fz_n"][i])
        if fx == "":
            assert np.isnan(a["fx_n"][i]) and np.isnan(a["fy_n"][i])
        else:
            assert (a["fx_n"][i], a["fy_n"][i]) == (fx, fy)
    inside = ~outside
    np.testing.assert_allclose(a["pos_m"][inside, 2],
                               np.interp(a["t_s"][inside], a["pose_t_s"], a["pose_pos_m"][:, 2]))
    got = Rotation.from_quat(a["quat_wxyz"][inside], scalar_first=True)
    raw = Rotation.from_quat(a["pose_quat_wxyz"], scalar_first=True)
    np.testing.assert_allclose(got.magnitude(), np.interp(a["t_s"][inside], a["pose_t_s"], raw.magnitude()))
    assert report["coverage"]["pair"]["valid"] == a["pair_valid"].sum()


def test_points_keep_native_rows_reference_changes_and_missing_ids(tmp_path, case):
    report, a = acquire(tmp_path, case)
    assert len(a["point_t_s"]) == len(case["points"])
    previous = {}
    frames = np.unique(a["point_t_s"])
    for i, (_, key, x, y, observed, ref) in enumerate(case["points"]):
        assert (a["point_id"][i], a["reference_id"][i]) == (str(key), ref)
        assert bool(a["point_observed"][i]) == bool(observed)
        seg, t = a["point_segment"][i], a["point_t_s"][i]
        frame = np.searchsorted(frames, t)
        if observed:
            np.testing.assert_array_equal(a["point_disp_m"][i], [x, y])
            assert seg > 0
            if key in previous:
                old_seg, old_frame, old_ref, old_t = previous[key]
                same = (old_frame + 1 == frame and ref == old_ref and old_seg > 0
                        and t - old_t <= report["max_gap_s"]["points"])
                assert (seg == old_seg) == same
        else:
            assert seg == 0 and np.isnan(a["point_disp_m"][i]).all()
        previous[key] = seg, frame, ref, t
    assert report["coverage"]["point_grid"]["missing_rows"] > 0
    assert report["coverage"]["hold_point_pair"]["total"] < len(case["points"])


def test_exact_limits_and_between_sample_hold_boundaries(case, tmp_path):
    spec = case["manifest"]
    for key, clock in spec["clocks"].items():
        spec["max_gap_s"][key] = clock["scale"]
    spec["clocks"]["force"]["offset_s"] += spec["clocks"]["force"]["scale"] / 2
    spec["hold"]["min_s"] = case["hold_end_s"] - case["hold_start_s"]
    report, arrays = acquire(tmp_path, case)
    assert report["eligible_hold"]
    for key in ("hold_start_s", "hold_end_s"):
        assert report[key] == case[key] and report[key] not in arrays["t_s"]


def test_force_shift_cannot_redefine_the_hold(tmp_path, case):
    case["manifest"]["clocks"]["force"]["offset_s"] += case["hold_end_s"]
    report, a = acquire(tmp_path, case)
    assert not a["pair_valid"].any() and a["force_valid"].any()
    assert not report["eligible_hold"] and report["hold_start_s"] is None
    assert a["point_pair_valid"].any()


def test_loss_of_clock_resolution_is_rejected(tmp_path, case):
    case["manifest"]["clocks"]["points"]["offset_s"] = np.finfo(float).max.item()
    with pytest.raises(ValueError, match="Clock mapping"):
        acquire(tmp_path, case)


def test_point_observations_survive_absent_motion_without_pairing(tmp_path, case):
    for row in case["pose"]:
        row[-1] = 0
    report, a = acquire(tmp_path, case)
    assert not report["eligible_hold"] and not a["pose_valid"].any()
    assert a["point_observed"].any() and not a["point_pair_valid"].any()
    assert np.all(a["point_pair_segment"] == 0)
    assert not list(pose_segments(tmp_path / "output"))


def test_force_only_and_labels_do_not_change_motion(tmp_path, case):
    first, a = acquire(tmp_path, case)
    del case["points"]
    case["manifest"]["has_points"] = False
    for row in case["force"]:
        if row[-1]:
            row[-2] = -row[-2]
    target = tmp_path / "changed"
    import_session(write_case(tmp_path / "other", case), target)
    second, b = load_session(target)
    assert "point_t_s" not in b and "points" not in second["coverage"]
    assert second["hold_start_s"] == first["hold_start_s"]
    np.testing.assert_array_equal(b["fz_n"], -a["fz_n"])
    for key in ("pose_t_s", "pose_pos_m", "pose_quat_wxyz", "pos_m", "quat_wxyz"):
        np.testing.assert_array_equal(a[key], b[key])
    for original, modified in zip(pose_segments(tmp_path / "output"), pose_segments(target), strict=True):
        for x, y in zip(original, modified, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("stream", ["pose", "force"])
@pytest.mark.parametrize("missing", [True, False])
def test_gap_cannot_be_bridged_by_resampling_or_hold_selection(tmp_path, case, stream, missing):
    rows = case[stream]
    middle = len(rows) // 2
    if missing:
        rows.pop(middle)
    else:
        rows[middle][1:-1] = [""] * (len(rows[middle]) - 2)
        rows[middle][-1] = 0
    report, a = acquire(tmp_path, case)
    assert not report["eligible_hold"] and report["hold_start_s"] is report["hold_end_s"] is None
    assert a["pair_segment"].max() > 1
    assert report["warnings"]
    if stream == "pose":
        t = a["pose_t_s"]
        gap = (a["t_s"] > t[middle-1]) & (a["t_s"] < t[middle + int(not missing)])
        assert gap.any() and np.isnan(a["pos_m"][gap]).all() and not a["pose_valid"][gap].any()
        assert len(list(pose_segments(tmp_path / "output"))) > 1


@pytest.mark.parametrize("fault", ["drift", "speed", "free", "short"])
def test_hold_requires_depth_velocity_drift_and_duration(case, tmp_path, fault):
    policy = case["manifest"]["hold"]
    if fault == "free":
        policy["contact_z_m"] = min(row[3] for row in case["pose"])
    elif fault == "short":
        policy["min_s"] = case["hold_end_s"] - case["hold_start_s"] + policy["min_s"]
    else:
        for i, row in enumerate(case["pose"]):
            row[1] += i * policy["drift_m"]
        if fault == "drift":
            policy["velocity_mps"] = 2 * policy["drift_m"] / case["manifest"]["clocks"]["pose"]["scale"]
        else:
            policy["velocity_mps"] = policy["drift_m"] / (2 * case["manifest"]["clocks"]["pose"]["scale"])
            policy["drift_m"] *= len(case["pose"])
    report, _ = acquire(tmp_path, case)
    assert not report["eligible_hold"] and report["warnings"]


@pytest.mark.parametrize("key", ["local_use_confirmed", "actual_pose", "independent_force",
                                 "basis", "scale", "max_gap_s", "min_s"])
def test_provenance_and_policy_required(tmp_path, case, key):
    spec = case["manifest"]
    if key in ("basis", "scale"):
        spec["clocks"]["points"][key] = "" if key == "basis" else 0
    elif key == "max_gap_s":
        spec[key]["pose"] = 0
    elif key == "min_s":
        spec["hold"][key] = False
    else:
        spec[key] = False
    with pytest.raises(ValueError, match=key):
        acquire(tmp_path, case)


@pytest.mark.parametrize("fault", ["duplicate", "quat", "axis", "time", "flag", "nan", "header", "missing"])
def test_malformed_stream_rejected(tmp_path, case, fault):
    if fault == "duplicate":
        case["points"].append(case["points"][-1])
    elif fault == "quat":
        case["pose"][0][4:8] = [0] * 4
    elif fault == "axis":
        case["force"][1][1] = 0
    elif fault == "time":
        case["pose"][-1][0] = case["pose"][0][0]
    elif fault == "flag":
        case["points"][0][-2] = "true"
    elif fault == "nan":
        case["force"][1][-2] = "NaN"
    elif fault == "missing":
        del case["points"]
    path = write_case(tmp_path / "input", case)
    if fault == "header":
        path.with_name("force.csv").write_text(HEADERS["pose"], encoding="utf-8")
    with pytest.raises(ValueError):
        import_session(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("file", ["aligned.npz", "report.json"])
def test_digest_rejects_tampering(tmp_path, case, file):
    report, _ = acquire(tmp_path, case)
    path = tmp_path / "output" / file
    if file == "report.json":
        report["eligible_hold"] = not report["eligible_hold"]
        path.write_text(json.dumps(report), encoding="utf-8")
    else:
        with path.open("ab") as stream:
            stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_session(path.parent)


@pytest.mark.skipif(not os.environ.get("TRE_PROFILE"), reason="L1/L2 replay needs a synthetic geometry profile")
def test_raw_pose_replay_has_no_observation_fields(case, tmp_path):
    from contact_field.objects import HalfSpace
    from contact_field.replay import load_record
    from contact_field.run import default_grid
    from world.pose_driven import load_world_record
    from world.run import PressWorld

    press = PressWorld()
    for row in case["pose"]:
        row[1:4] = press.body_position(row[3]).tolist()
        row[4:8] = press.quat.tolist()
    case["manifest"]["hold"]["contact_z_m"] = float(press.contact_origin[2])
    case["pose"].pop(len(case["pose"]) // 2)
    _, a = acquire(tmp_path, case)
    grid = default_grid()
    records = list(replay_segments(tmp_path / "output", obj=HalfSpace(), grid=grid, fingertip=press.fingertip))
    assert len(records) == a["pose_raw_segment"].max() > 1
    for number, world, field in records:
        mask = a["pose_raw_segment"] == number
        np.testing.assert_array_equal(world.t_s, a["pose_t_s"][mask])
        np.testing.assert_array_equal(world.fingertip_pos_m, a["pose_pos_m"][mask])
        np.testing.assert_array_equal(world.fingertip_quat_wxyz, a["pose_quat_wxyz"][mask])
        assert field.metadata["frames"] == len(world.t_s)
        assert field.tables["frames"]["contact_visible"].any()
        assert not {"fz_n", "point_disp_m", "point_observed"} & field.tables["frames"].keys()
        directory = tmp_path / str(number)
        world.save(directory)
        field.save(directory)
        np.testing.assert_array_equal(load_world_record(directory).t_s, world.t_s)
        np.testing.assert_array_equal(load_record(directory).depth_m, field.depth_m)


def _common(case, stream, row):
    clock = case["manifest"]["clocks"][stream]
    return clock["scale"] * row[0] + clock["offset_s"]


def _invalidate(row):
    row[1:-1] = [""] * (len(row) - 2)
    row[-1] = 0


def _stop_and_read(case):
    """Pose measured only while stationary in the hold, as on a stop-and-read rig (v0.1.3). Force samples fall between
    pose samples, so no force sample sits on a hold boundary and the v0.1.2 bracketing rule cannot be satisfied."""
    clock = case["manifest"]["clocks"]["force"]
    clock["offset_s"] += clock["scale"] / 2
    for row in case["pose"]:
        if not case["hold_start_s"] <= _common(case, "pose", row) <= case["hold_end_s"]:
            _invalidate(row)
    return case


def test_stop_and_read_hold_is_bounded_by_measured_pose(tmp_path, case):
    report, a = acquire(tmp_path, _stop_and_read(case))
    assert report["eligible_hold"]
    assert (report["hold_start_s"], report["hold_end_s"]) == (case["hold_start_s"], case["hold_end_s"])
    inside = (a["t_s"] >= report["hold_start_s"]) & (a["t_s"] <= report["hold_end_s"])
    assert inside.any() and a["pair_valid"][inside].all() and len(set(a["pair_segment"][inside])) == 1
    outside = ~inside & a["force_valid"]
    assert outside.any() and not a["pair_valid"][outside].any() and np.isnan(a["pos_m"][outside]).all()
    before = np.searchsorted(a["t_s"], report["hold_start_s"], side="right") - 1
    assert a["t_s"][before] < report["hold_start_s"] and not a["pair_valid"][before]   # v0.1.2 bracket fails here


@pytest.mark.parametrize("fault", ["unpaired_force", "split_pair", "estimated_middle"])
def test_stop_and_read_hold_rejects_missing_support(tmp_path, case, fault):
    _stop_and_read(case)
    in_hold = lambda stream, row: case["hold_start_s"] < _common(case, stream, row) < case["hold_end_s"]
    if fault == "unpaired_force":
        row = [r for r in case["force"] if in_hold("force", r)][1]
        _invalidate(row)
    elif fault == "split_pair":
        rows = [r for r in case["force"] if in_hold("force", r)]
        case["force"].remove(rows[len(rows) // 2])
    else:
        for row in case["pose"]:
            if in_hold("pose", row):
                _invalidate(row)
    report, _ = acquire(tmp_path, case)
    assert not report["eligible_hold"] and report["hold_start_s"] is report["hold_end_s"] is None
    assert report["warnings"]


def test_stop_and_read_hold_with_a_gap_in_the_middle_is_rejected(tmp_path, case):
    """A measured run that is long enough but ends at a pose break while contact continues is an interrupted hold."""
    _stop_and_read(case)
    case["manifest"]["hold"]["min_s"] = (case["hold_end_s"] - case["hold_start_s"]) / 2
    rows = [r for r in case["pose"] if r[-1]]
    _invalidate(rows[-2])
    report, _ = acquire(tmp_path, case)
    assert not report["eligible_hold"] and report["hold_start_s"] is None
    assert any("pose gap" in w for w in report["warnings"])


@pytest.mark.xfail(strict=True, reason="Known v0.1.2 defect kept for bit-identical outputs; fix planned for v0.1.4: "
                   "when force samples coincide with pose samples at both run ends, the v0.1.2 bracket accepts a run "
                   "that ends at a pose break while stationary contact continues")
def test_coincident_samples_do_not_hide_a_gap_in_the_hold(tmp_path, case):
    case["manifest"]["hold"]["min_s"] = (case["hold_end_s"] - case["hold_start_s"]) / 2
    rows = [r for r in case["pose"] if case["hold_start_s"] <= _common(case, "pose", r) <= case["hold_end_s"]]
    _invalidate(rows[-2])
    report, a = acquire(tmp_path, case)
    assert report["hold_start_s"] in a["t_s"] and report["hold_end_s"] in a["t_s"]
    assert not report["eligible_hold"]


def test_stop_and_read_hold_one_pose_frame_short_of_min_s_is_rejected(tmp_path, case):
    """The force-span tolerance (min_s - 2 force gaps) never replaces the pose-duration criterion."""
    _stop_and_read(case)
    frame = case["manifest"]["clocks"]["pose"]["scale"]
    case["manifest"]["hold"]["min_s"] = case["hold_end_s"] - case["hold_start_s"] + frame
    report, _ = acquire(tmp_path, case)
    assert not report["eligible_hold"] and report["hold_start_s"] is None
    assert "No qualifying stationary contact in the raw pose stream" in report["warnings"]
