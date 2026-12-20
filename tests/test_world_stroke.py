"""Verify lateral stroke kinematics and tangential velocity."""

import numpy as np
import pytest

from contact_field.acceptance_quantities import g28_stroke_vt
from contact_field.run import compute_record, default_grid
from world.run import StrokeWorld
from world.scenarios import StrokeProgram, StrokeScenario
from world.trajectory import PHASES, STROKE_PHASES, stroke_at, stroke_duration_s
from tre_config import param

CASE = param("tests.world_stroke")


@pytest.fixture(scope="module")
def runs():
    grid, out = default_grid(param("geometry.grid.binning")), {}
    for angle in CASE["angles_deg"]:
        world = StrokeWorld(StrokeScenario(angle))
        record = world.run()
        out[angle] = (world, record, compute_record(record, grid))
    return out


def test_press_phases_are_unchanged_and_stroke_has_its_own_tuple():
    assert PHASES == ("pre_contact", "approach", "press", "hold", "release", "retract", "post")
    assert STROKE_PHASES[:4] == PHASES[:4] and "stroke" in STROKE_PHASES and "hold2" in STROKE_PHASES


def test_stroke_program_shape():
    p = StrokeProgram()
    t = np.arange(1, int(stroke_duration_s(p) / CASE["period_s"])) * CASE["period_s"]
    gap, off, phase = stroke_at(p, t)
    st = phase == STROKE_PHASES.index("stroke")
    np.testing.assert_allclose(gap[st], -p.depth_m)                         # depth held during the stroke
    assert off[st].min() >= 0 and off[st].max() <= p.length_m
    rate = np.diff(off[st]) / np.diff(t[st])
    np.testing.assert_allclose(rate, p.stroke_rate_mps, rtol=1e-9)
    assert off[phase == STROKE_PHASES.index("hold")].max() == 0.0
    np.testing.assert_allclose(off[phase == STROKE_PHASES.index("release")], p.length_m)


def test_stroke_world_moves_along_the_plate_at_constant_gap(runs):
    for angle, (world, record, field) in runs.items():
        m = record.metadata
        assert m["valid"] and m["phases"] == list(STROKE_PHASES)
        d = world.stroke_direction_world
        assert abs(d @ world.normal) < 1e-12
        st = record.phase == STROKE_PHASES.index("stroke")
        lateral = (record.fingertip_pos_m - record.fingertip_pos_m[0]) @ d
        assert lateral[st].max() - lateral[st].min() == pytest.approx(world.stroke_program.length_m, abs=CASE["stroke_tol_m"])
        np.testing.assert_allclose(record.fingertip_pos_m[st] @ world.normal,
                                   (world.body_position(-world.stroke_program.depth_m) @ world.normal), atol=1e-12)
        assert set(np.unique(field.patch_id).tolist()) == {1}                 # one patch, carried along


def test_g28_vt_equals_commanded_stroke_velocity_and_off_axis_fails(runs):
    for angle, (world, record, field) in runs.items():
        v_cmd = world.stroke_direction_world * world.stroke_program.stroke_rate_mps
        result = g28_stroke_vt(record, field, v_cmd)
        assert result["status"] == "pass", (angle, result)
        a = np.radians(CASE["rotation_error_deg"])
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        bad = g28_stroke_vt(record, field, Rz @ v_cmd)
        assert bad["status"] == "fail" and CASE["min_error_mps"] < bad["max_vt_error_mps"] < CASE["max_error_mps"]
