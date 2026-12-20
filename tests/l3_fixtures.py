"""Shared fixtures for the layer 3 tests: a saved ball-press layer 1 + layer 2 record and a v2 episode."""

import numpy as np

from contact_field.run import default_grid, run_scenario
from episode_contract import episode_v2_from_record
from episode_contract.tactile_out import N_MARKERS, TactileOut
from synth.library import REFERENCE_MATERIAL, synthetic_materials_a
from world.scenarios import BallPressScenario, PressProgram
from tre_config import param

CASE = param("tests.l3_fixtures")


def save_ball_record(directory, angle=CASE["angle_deg"], depth_m=CASE["depth_m"]):
    world, record, field = run_scenario(BallPressScenario(angle, PressProgram(depth_m=depth_m)),
                                                  default_grid(param("geometry.grid.binning")))
    record.save(directory)
    field.save(directory)
    return directory


def placeholder_out(t_s, contact):
    """A tactile output of the right shape on the episode clock (placeholder response)."""
    T = len(t_s)
    fc = np.full((T, 3), np.nan)
    fc[contact] = 0.0
    return TactileOut(np.asarray(t_s, float), np.zeros((T, 3)), fc, np.zeros((T, N_MARKERS, 2)),
                      np.ones((T, N_MARKERS), bool), np.zeros((T, N_MARKERS, 3)))


def reference_a():
    return next(m for m in synthetic_materials_a() if m.material_id == REFERENCE_MATERIAL)


def build_episode(record_dir, episode_id="ep_ref_ball0_d1"):
    from contact_field.replay import load_record

    frames = load_record(record_dir).tables["frames"]
    contact = np.asarray(frames["contact_visible"], bool)
    t_s = np.load(record_dir / "world.npz")["t_s"]
    return episode_v2_from_record(record_dir, reference_a(), episode_id=episode_id, action_type="press",
                                  out=placeholder_out(t_s, contact), generator="fixture-placeholder",
                                  tags={"probe": "ball, material from A (geometry only in layer 1)"})
