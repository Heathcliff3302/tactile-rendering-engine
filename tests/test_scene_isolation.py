"""Public profile checks, including failures using generated fixtures only."""
import copy
import hashlib
import json

import numpy as np
import pytest

from world import variant as V
from world.fingertip import FingertipModel
from world.run import BallPressWorld
from world.scenarios import BallPressScenario
from tre_config import param

CASE = param("tests.scene_isolation")


@pytest.mark.parametrize("bad", ["", None, " ", 1, "../x"])
def test_reference_never_defaults_to_active_profile(bad):
    with pytest.raises(ValueError, match="variant"):
        V.check_variant_ref(dict(V.active_variant().ref(), id=bad), "record")


def test_unknown_variant_does_not_fall_back(monkeypatch):
    monkeypatch.setenv("TRE_FINGERTIP_VARIANT", "unknown-profile")
    with pytest.raises(FileNotFoundError):
        V.active_variant()


@pytest.mark.parametrize("bad", ["../sample", "a/b", r"..\file", "D:part", "", None])
def test_unsafe_mesh_name_rejected(bad):
    v = copy.deepcopy(V.active_variant().data)
    v["parts"]["value"]["gel"] = [bad]
    with pytest.raises(ValueError, match="mesh part"):
        V._validate(v, "fixture")


def test_only_procedural_profile_is_accepted(tmp_path):
    data = copy.deepcopy(V.active_variant().data)
    data["variant_id"] = "fixture"
    data["geometry"] = {"kind": "mesh"}
    (tmp_path/"fixture.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported geometry"):
        V.load_variant("fixture", tmp_path)


def test_vertex_tree_matches_exhaustive_sphere_distance():
    world = BallPressWorld(BallPressScenario())
    for angle in CASE["angles_deg"]:
        world.set_contact_angle(angle)
        for gap in CASE["gaps_m"]:
            for shift in CASE["shifts_m"]:
                pos = world.body_position(gap) + np.array([shift, 0, 0])
                for vertices in (world._gel, world._shell, world._rigid):
                    x = vertices @ world.R.T + pos
                    exact = np.linalg.norm(x - world.ball.centre_world_m, axis=1).min() - world.ball.radius_m
                    assert world.sphere_distance(vertices, pos) == pytest.approx(exact, abs=1e-14)
