"""Body-frame positions must agree between the contact field and the response input."""

import csv

import numpy as np
import pytest

from episode_contract.frames import contact_point_body, legacy_gel_centre, probe_pos_compat

from l3_fixtures import build_episode, save_ball_record
from tre_config import param

CASE = param("tests.l3_w1_frame")


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    d = save_ball_record(tmp_path_factory.mktemp("rec") / "ball0_d1")
    return build_episode(d), d


def _csv_contact_point(record_dir):
    with open(record_dir / "contact_frames.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return np.array([[float(r[f"contact_point_{a}_b"]) if r[f"contact_point_{a}_b"] else np.nan for a in "xyz"]
                     for r in rows])


def test_episode_contact_point_equals_the_layer2_csv_in_the_body_frame(episode):
    ep, d = episode
    ref = _csv_contact_point(d)
    contact = np.isfinite(ref).all(1)
    assert contact.sum() > CASE["min_phase_frames"] and (~contact).sum() > CASE["min_phase_frames"]
    np.testing.assert_array_equal(np.isfinite(ep.contact_point_body_m).all(1), contact)
    assert np.abs(ep.contact_point_body_m[contact] - ref[contact]).max() <= 1e-12


def test_the_v1_gel_centre_origin_is_a_millimetre_error(episode):
    """Must-fail: an episode built in the v1 gel-centre frame does not match layer 2."""
    ep, d = episode
    ref = _csv_contact_point(d)
    contact = np.isfinite(ref).all(1)
    legacy = legacy_gel_centre(ep.contact_point_body_m[contact])
    err = np.abs(legacy - ref[contact]).max()
    assert err > CASE["min_offset_m"]                                       # millimetre level
    with pytest.raises(AssertionError):
        assert err <= 1e-12


def test_probe_pos_is_derived_backward_compat_only(episode):
    ep, _ = episode
    from contact_field.replay import load_record
    frames = load_record(ep.record_path).tables["frames"]
    contact = np.isfinite(ep.contact_point_body_m).all(1)
    np.testing.assert_array_equal(ep.probe_pos_m[contact, :2], ep.contact_point_body_m[contact, :2])
    np.testing.assert_array_equal(ep.probe_pos_m[:, 2], frames["indentation_nominal_m"])
    assert np.isfinite(ep.probe_pos_m).all()                # predicted point fills frames without contact
    np.testing.assert_array_equal(probe_pos_compat(frames, ep.pose_body), ep.probe_pos_m)
    np.testing.assert_array_equal(contact_point_body(frames), ep.contact_point_body_m)
