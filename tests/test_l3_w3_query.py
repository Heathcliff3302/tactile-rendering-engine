"""Episode query boundaries, reference integrity and legacy compatibility."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from episode_contract import SCHEMA, SCHEMA_V1, Episode, EpisodeV2, QueryV2
from episode_contract.frames import TIMING_ARRAYS, record_content_hash

from l3_fixtures import build_episode, save_ball_record
from tre_config import param

CASE = param("tests.l3_w3_query")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("w3")
    d = save_ball_record(root / "ball0_d1")
    ep = build_episode(d)
    return root, d, ep


def _rewrite_npz(path, key, mutate):
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays[key] = arrays[key].copy()
    mutate(arrays[key])
    np.savez_compressed(path, **arrays)


def test_v2_round_trip_is_bitwise(built, tmp_path):
    _, _, ep = built
    back = EpisodeV2.load(ep.save(tmp_path / "ep"))
    assert SCHEMA == "tre-episode/v2"
    for k in ("t_s", "pose_body", "b", "b_available", "probe_pos_m"):
        np.testing.assert_array_equal(getattr(back, k), getattr(ep, k), err_msg=k)
    np.testing.assert_array_equal(back.contact_point_body_m, ep.contact_point_body_m)
    for k in ("force_body_n", "force_contact_n", "marker_disp_px", "marker_valid", "marker_disp_surface_m"):
        np.testing.assert_array_equal(getattr(back.out, k), getattr(ep.out, k), err_msg=k)
    assert back.a == ep.a and back.sensor == ep.sensor
    assert back.field_ref["content_hash"] == ep.field_ref["content_hash"]
    assert back.record_path == ep.record_path
    assert not Path(json.loads((tmp_path / "ep" / "episode.json").read_text(encoding="utf-8"))
                    ["field_ref"]["record_dir"]).is_absolute()
    q = back.query()
    assert isinstance(q, QueryV2) and not hasattr(q, "out")
    assert q.b.shape == (q.n_frames, 15) and q.pose_body.shape == (q.n_frames, 7)


def test_content_hash_ignores_wall_clock_timing_only(built, tmp_path):
    _, d, ep = built
    copy = shutil.copytree(d, tmp_path / "timing")
    for key in TIMING_ARRAYS:
        _rewrite_npz(copy / "contact_field.npz", key, lambda a: a.__iadd__(CASE["shift"]))
    assert record_content_hash(copy) == ep.field_ref["content_hash"]
    row = CASE["corrupt_frame"]
    _rewrite_npz(copy / "contact_field.npz", "f_footprint_m2",
                 lambda a: a.__setitem__(row, a[row] * CASE["footprint_scale"]))
    assert record_content_hash(copy) != ep.field_ref["content_hash"]


def test_tampered_layer2_record_is_refused_at_load(built, tmp_path):
    """L3-G5 must-fail: change any value of the layer 2 record (not compute_ms)."""
    root, d, ep = built
    saved = ep.save(tmp_path / "ep")
    EpisodeV2.load(saved)                                                  # intact: loads
    original = (d / "contact_field.npz").read_bytes()
    try:
        _rewrite_npz(d / "contact_field.npz", "depth_m", lambda a: a.__setitem__(0, a[0] * CASE["depth_scale"]))
        with pytest.raises(ValueError, match="content hash mismatch"):
            EpisodeV2.load(saved)
    finally:
        (d / "contact_field.npz").write_bytes(original)
    EpisodeV2.load(saved)


def test_episode_b_that_does_not_come_from_the_record_is_refused(built, tmp_path):
    _, _, ep = built
    saved = ep.save(tmp_path / "ep")
    index = (CASE["query_frame"], 0)
    _rewrite_npz(saved / "arrays.npz", "b", lambda a: a.__setitem__(index, a[index] * CASE["query_scale"]))
    with pytest.raises(ValueError, match=r"differs from its layer 2 record in \['b'\]"):
        EpisodeV2.load(saved)


def test_b_frames_must_equal_t_s(built):
    _, _, ep = built
    from dataclasses import replace
    with pytest.raises(ValueError, match="frames must equal t_s"):
        replace(ep, b=ep.b[:-1], b_available=ep.b_available[:-1])


def test_v1_posing_as_v2_is_refused(tmp_path):
    from synth import make_dataset
    v1 = make_dataset(seed=CASE["v1_seed"], presses_per_material=1, strokes_per_material=CASE["v1_seed"])[CASE["v1_seed"]]
    d = v1.save(tmp_path / "v1")
    with pytest.raises(ValueError, match="unsupported schema"):
        EpisodeV2.load(d)
    meta = json.loads((d / "episode.json").read_text(encoding="utf-8"))
    assert meta["schema"] == SCHEMA_V1
    meta["schema"] = SCHEMA
    (d / "episode.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="not a v2 episode"):
        EpisodeV2.load(d)
    assert Episode.load.__qualname__ == "Episode.load"


def test_contract_hash_drift_is_refused(built, tmp_path):
    _, _, ep = built
    saved = ep.save(tmp_path / "ep")
    meta = json.loads((saved / "episode.json").read_text(encoding="utf-8"))
    meta["contracts"]["contact_b"] = "0" * 64
    (saved / "episode.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="contract hashes"):
        EpisodeV2.load(saved)


def test_record_dir_is_relative_and_the_dataset_can_move(built, tmp_path):
    """Portability: no absolute path stored; moving episode + record together keeps it loadable."""
    _, d, ep = built
    moved = tmp_path / "dataset"
    shutil.copytree(d, moved / "records" / d.name)
    saved = EpisodeV2(**{**ep.__dict__, "record_path": (moved / "records" / d.name).resolve()}).save(
        moved / "episodes" / "ep")
    stored = json.loads((saved / "episode.json").read_text(encoding="utf-8"))["field_ref"]["record_dir"]
    assert stored == f"../../records/{d.name}"
    relocated = tmp_path / "elsewhere"
    shutil.move(str(moved), str(relocated))
    back = EpisodeV2.load(relocated / "episodes" / "ep")
    assert back.record_path == (relocated / "records" / d.name).resolve()
    bad = json.loads(((relocated / "episodes" / "ep") / "episode.json").read_text(encoding="utf-8"))
    bad["field_ref"]["record_dir"] = (relocated / "records" / d.name).resolve().as_posix()
    ((relocated / "episodes" / "ep") / "episode.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="relative path"):
        EpisodeV2.load(relocated / "episodes" / "ep")
