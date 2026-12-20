"""Layer 1 (MuJoCo world) checks: body geometry, pose convention, command semantics,
one-way coupling, validity flags, determinism. Engineering checks, not acceptance."""

import mujoco
import numpy as np
import pytest

from world.fingertip import OPTICAL_AXIS, PARTS, FingertipModel
from world.run import PressWorld
from world.scenarios import PressProgram, PressScenario, classic_matrix
from world.trajectory import PHASES, duration_s, gap_at
from world.view import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_UP, LiveState, gap_figure
from tre_config import param

CASE = param("tests.world")


@pytest.fixture(scope="module")
def fingertip():
    return FingertipModel()


def _world(fingertip, angle=CASE["neutral_deg"], depth_mm=CASE["depth_mm"]):
    return PressWorld(PressScenario(angle, PressProgram(depth_m=depth_mm * 1e-3)), fingertip)


def _gel_min_height(world):
    """Lowest point of the rendered gel mesh above the plate, read back from MuJoCo."""
    model, data = world.model, world.data
    geom = model.geom(PARTS["gel"][0]).id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    verts = model.mesh_vert[start:start + count] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    return float(verts[:, 2].min()), verts[int(np.argmin(verts[:, 2]))]


def test_dome_generated_in_mm(fingertip):
    gel = fingertip.triangles_mm("gel")
    size = gel.reshape(-1, 3).max(0) - gel.reshape(-1, 3).min(0)
    assert CASE["min_width_mm"] < size[0] < CASE["max_width_mm"] and CASE["min_width_mm"] < size[1] < CASE["max_width_mm"]
    assert fingertip.provenance == "synthetic"


def test_sensing_centre_lies_on_the_optical_axis(fingertip):
    centre = fingertip.sensing_centre
    point_mm = centre["point_m"] * 1e3
    from world.fingertip import LENS_CENTRE_MM
    offset = point_mm - LENS_CENTRE_MM
    assert np.linalg.norm(np.cross(offset, OPTICAL_AXIS)) < 1e-6
    assert CASE["min_thickness_m"] < centre["gel_thickness_along_axis_m"] < CASE["max_thickness_m"]
    assert 0.0 < centre["normal_tilt_from_base_deg"] < 90.0


def test_zero_angle_puts_first_contact_at_the_camera_centre(fingertip):
    world = _world(fingertip, CASE["neutral_deg"])
    world.reset()
    world.set_gap(0.0)
    mujoco.mj_forward(world.model, world.data)
    sensing_world = world.R @ fingertip.sensing_centre["point_m"] + world.contact_origin
    assert sensing_world[2] == pytest.approx(0.0, abs=CASE["z_tolerance_m"])          # at the plate
    assert np.linalg.norm(sensing_world[:2]) < CASE["max_offset_m"]


def test_plate_is_fixed_and_fingertip_rotates(fingertip):
    a, b = _world(fingertip, -CASE["tilt_deg"]), _world(fingertip, CASE["tilt_deg"])
    assert a.model.body("plate").quat.tolist() == [1, 0, 0, 0]
    assert not np.allclose(a.quat, b.quat)
    tip = np.array([0.0, 1.0, 0.0])                                    # body +y = towards the tip
    assert (b.R @ tip)[2] < (a.R @ tip)[2]                            # + angle = tip towards plate


@pytest.mark.parametrize("angle", CASE["angles_deg"])
@pytest.mark.parametrize("gap_mm", CASE["gaps_mm"])
def test_commanded_gap_is_the_gel_plate_distance(fingertip, angle, gap_mm):
    world = _world(fingertip, angle)
    world.reset()
    world.set_gap(gap_mm * 1e-3)
    mujoco.mj_forward(world.model, world.data)
    height, lowest = _gel_min_height(world)
    assert height == pytest.approx(gap_mm * 1e-3, abs=CASE["gap_tolerance_m"])
    assert np.linalg.norm(lowest[:2]) < CASE["max_offset_m"]                          # contact stays at the world origin


def test_fingertip_never_collides(fingertip):
    world = _world(fingertip, CASE["neutral_deg"], CASE["deep_mm"])
    for role in PARTS:
        for part in PARTS[role]:
            geom = world.model.geom(part)
            assert geom.contype[0] == 0 and geom.conaffinity[0] == 0
    world.reset()
    world.set_gap(-CASE["deep_m"])
    mujoco.mj_step(world.model, world.data)
    assert world.data.ncon == 0


def test_validity_flags(fingertip):
    ok = _world(fingertip, CASE["neutral_deg"], CASE["depth_mm"]).run().metadata
    bottom = _world(fingertip, -CASE["tilt_deg"], CASE["deep_mm"]).run().metadata
    bad = _world(fingertip, CASE["interference_deg"], CASE["depth_mm"]).run().metadata
    assert ok["valid"] and not ok["gel_bottom_out"]
    assert bottom["valid"] and bottom["gel_bottom_out"] and bottom["warnings"]
    assert not bad["valid"] and bad["fixture_interference"] and bad["rigid_min_clearance_m"] < 0


def test_program_reaches_depth_and_holds():
    program = PressProgram(depth_m=CASE["hold_depth_m"], hold_s=CASE["hold_s"])
    t = np.arange(0.0, duration_s(program), CASE["period_s"])
    gap, phase = gap_at(program, t)
    assert gap.min() == pytest.approx(-CASE["hold_depth_m"])
    hold = t[phase == PHASES.index("hold")]
    assert hold[-1] - hold[0] == pytest.approx(CASE["hold_s"], abs=CASE["hold_tol_s"])
    assert np.all(np.diff(phase) >= 0)
    assert np.max(np.abs(np.diff(gap))) < CASE["max_gap_change_m"]


def test_press_rate_is_the_declared_rate():
    program = PressProgram(depth_m=CASE["press_depth_m"], press_rate_mps=CASE["speed_mps"])
    t = np.arange(0.0, duration_s(program), CASE["period_s"])
    gap, phase = gap_at(program, t)
    rate = -np.diff(gap[phase == PHASES.index("press")]) / CASE["period_s"]
    assert rate.mean() == pytest.approx(CASE["speed_mps"], rel=CASE["speed_rel"])


def test_run_is_deterministic_and_self_consistent(fingertip):
    a, b = _world(fingertip, CASE["tilt_deg"]).run(), _world(fingertip, CASE["tilt_deg"]).run()
    np.testing.assert_array_equal(a.fingertip_pos_m, b.fingertip_pos_m)
    world = _world(fingertip, CASE["tilt_deg"])
    np.testing.assert_allclose((a.fingertip_pos_m - world.contact_origin) @ world.normal,
                               a.commanded_gap_m, atol=1e-9)


def test_record_round_trip(tmp_path, fingertip):
    record = _world(fingertip).run()
    record.save(tmp_path)
    loaded = np.load(tmp_path / "world.npz")
    np.testing.assert_array_equal(loaded["commanded_gap_m"], record.commanded_gap_m)
    assert (tmp_path / "world.json").exists()


def test_classic_matrix():
    matrix = classic_matrix()
    assert len(matrix) == CASE["matrix_count"] and {s.contact_angle_deg for s in matrix} == set(CASE["angles_deg"])


def test_viewer_keys_and_figure():
    state = LiveState(CASE["view_angle"], CASE["press_depth_m"], CASE["speed_mps"])
    state.restart = False
    for key in (KEY_UP, KEY_RIGHT, KEY_RIGHT):
        state.on_key(key)
    assert state.depth_m == pytest.approx(CASE["adjusted_depth_m"])
    assert state.angle_deg == CASE["adjusted_angle_deg"] and state.restart
    state.on_key(KEY_LEFT)
    state.on_key(KEY_DOWN)
    assert state.angle_deg == CASE["restored_angle_deg"] and state.depth_m == pytest.approx(CASE["press_depth_m"])
    state.on_key(KEY_SPACE)
    assert state.paused
    fig = gap_figure(PressProgram(), CASE["elapsed_s"])
    assert fig.linepnt[0] == CASE["plot_samples"] and fig.linepnt[1] == 2
