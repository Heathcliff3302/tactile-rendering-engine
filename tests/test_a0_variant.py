"""Check independent default geometry, invalidation and explicit refusal of stale records."""
import json
import copy
from pathlib import Path

import numpy as np
import pytest

from world import variant as V
from tre_config import param

CASE = param("tests.a0_variant")

def test_dome_default_matches_profile():
    v = V.active_variant()
    assert v.variant_id == CASE["variant_id"]
    assert v.data["geometry"] == CASE["geometry"]
    assert v.parts["gel"] == ("dome",)
    assert np.array_equal(v.lens_centre_mm, CASE["lens_centre_mm"])
    assert np.array_equal(v.optical_axis, CASE["optical_axis"])
    c = v.camera
    assert [c[k] for k in ("width", "height", "f_mm", "pitch_mm", "k", "cx", "cy")] == CASE["projection"]

    assert v.gel_thickness_m == CASE["thickness_m"]
    from contact_field.camera import FisheyeCamera
    from world.fingertip import FingertipModel
    assert FisheyeCamera() == FisheyeCamera.from_variant(v)
    assert FingertipModel().sensing_centre["gel_thickness_along_axis_m"] == pytest.approx(v.gel_thickness_m)


def test_every_value_has_provenance_and_finger_probe_matches():
    from episode_contract import finger_probe as FP

    d = V.load_variant(CASE["variant_id"]).data
    for key in ("geometry_source", "parts", "lens_centre_body_mm", "optical_axis_body", "camera", "gel_thickness_m",
                "finger_probe"):
        assert d[key].get("provenance"), key
    assert d["finger_probe"]["schema_hash"] == FP.SCHEMA_HASH


def _moved_variant(tmp_path, dz_mm=CASE["offset_mm"]) -> Path:
    """A copy of the variant directory with the active profile's lens centre moved by ``dz_mm`` along z."""
    vdir = tmp_path / "variants"
    vdir.mkdir()
    p = vdir / (CASE["variant_id"] + ".json")
    data = copy.deepcopy(V.active_variant().data)
    data["lens_centre_body_mm"]["value"][2] += dz_mm
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return vdir


def test_moving_the_lens_changes_the_grid_cache_key(tmp_path):
    from contact_field.camera import FisheyeCamera
    from contact_field.grid import _cache_key
    from world.fingertip import FingertipModel

    cam = FisheyeCamera().downsampled(param("geometry.grid.binning"))
    old = FingertipModel()
    new = FingertipModel(variant=V.load_variant(CASE["variant_id"], _moved_variant(tmp_path)))
    assert new.variant.content_hash != old.variant.content_hash
    assert _cache_key(cam, new) != _cache_key(cam, old)


def test_variant_change_is_refused_when_loading(tmp_path, monkeypatch):
    """Must-fail: records/episodes built under the original geometry are refused once the variant moves."""
    from contact_field.replay import load_record
    from episode_contract import EpisodeV2
    from l3_fixtures import build_episode, save_ball_record

    record = save_ball_record(tmp_path / "record")
    ep_dir = build_episode(record).save(tmp_path / "episode")
    rec_dir = EpisodeV2.load(ep_dir, verify_record=False).record_path     # loads under the real variant
    load_record(rec_dir)
    monkeypatch.setattr(V, "VARIANT_DIR", _moved_variant(tmp_path))
    with pytest.raises(ValueError, match="changed since the record was built"):
        load_record(rec_dir)
    with pytest.raises(ValueError, match="changed since the record was built"):
        EpisodeV2.load(ep_dir, verify_record=False)


def test_a_v2_record_without_a_variant_is_refused(tmp_path):
    from contact_field.replay import _check_variant

    with pytest.raises(ValueError, match="names no fingertip variant"):
        _check_variant({"schema": "x"}, tmp_path, v1=False)
    _check_variant({"schema": "x"}, tmp_path, v1=True)
