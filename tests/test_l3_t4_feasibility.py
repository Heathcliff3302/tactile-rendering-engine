"""Verify visibility, clearance and contact support for the motion matrix."""

import numpy as np
import pytest

from contact_field.run import default_grid, run_scenario
from world.scenarios import (BALL_DEPTHS_M, BallPressScenario, BallStrokeScenario, PressProgram, StrokeProgram)
from tre_config import param

CASE = param("tests.l3_t4_feasibility")

GRID = default_grid(param("geometry.grid.binning"))


def _check(scenario, *, stroke=False):
    world, record, field = run_scenario(scenario, GRID)
    contact = field.n_contact > 0
    assert record.metadata["valid"], (scenario.name, record.metadata["invalid_reason"])
    assert contact.sum() >= CASE["min_frames"], (scenario.name, int(contact.sum()))
    assert not field.touches_view_edge[contact].any(), (scenario.name, "contact reaches the view edge")
    if stroke:
        from world.trajectory import STROKE_PHASES

        steady = record.phase == STROKE_PHASES.index("stroke")
        assert field.n_contact[steady].min() > 0                           # contact held all the way
    return record, field


@pytest.mark.parametrize("angle", CASE["angles_deg"])
@pytest.mark.parametrize("depth", CASE["depths_m"])
def test_ball_press_matrix_is_feasible(angle, depth):
    _check(BallPressScenario(angle, PressProgram(depth_m=depth)))


@pytest.mark.parametrize("direction", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
@pytest.mark.parametrize("rate", CASE["speeds_mps"])
def test_ball_stroke_is_feasible(direction, rate):
    record, field = _check(BallStrokeScenario(program=StrokeProgram(depth_m=CASE["depth_m"], length_m=CASE["length_m"],
                                                                   stroke_rate_mps=rate),
                                              direction_world=direction), stroke=True)
    assert set(np.unique(field.patch_id).tolist()) == {1}
    assert record.metadata["stroke_direction_world"] == list(np.asarray(direction, float))


@pytest.mark.parametrize("direction", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
def test_extended_ball_stroke_still_holds_contact(direction):
    _check(BallStrokeScenario(program=StrokeProgram(depth_m=CASE["depth_m"], length_m=CASE["long_length_m"],
                                                      stroke_rate_mps=CASE["speed_mps"]),
                              direction_world=direction), stroke=True)
