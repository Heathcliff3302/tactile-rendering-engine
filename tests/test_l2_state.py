"""Interaction state machine, G29 through G31."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import contact_field.state as state_module
from contact_field.acceptance_quantities import g25_gap_mesh_matches_layer1, g29_state_sequence, g31_events
from contact_field.objects import HalfSpace
from contact_field.run import compute_record, default_grid, run_scenario
from contact_field.state import (IS_V2_CONTACT_MODE, STATE_PARAMS, StateMachine, classify, frame_signals,
                                 min_dwell_frames)
from world.run import StrokeWorld
from world.scenarios import StrokeScenario, classic_matrix
from world.trajectory import PHASES, STROKE_PHASES
from tre_config import param

CASE = param("tests.l2_state")

PRESS_SEQUENCE = ["none", "approaching", "pressing", "holding", "releasing", "separated", "none"]


@pytest.fixture(scope="module")
def runs():
    grid, out, fingertip = default_grid(param("geometry.grid.binning")), [], None
    for scenario in classic_matrix():
        world, record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        sig = frame_signals(record, field, world.fingertip.vertices_m("gel"), HalfSpace())
        out.append((scenario.name, world, record, field, sig, PHASES))
    for angle in CASE["stroke_angles_deg"]:
        world = StrokeWorld(StrokeScenario(angle), fingertip)
        record = world.run()
        field = compute_record(record, grid)
        sig = frame_signals(record, field, world.fingertip.vertices_m("gel"), HalfSpace())
        out.append((f"stroke{angle:+g}", world, record, field, sig, STROKE_PHASES))
    return out


def test_classifier_takes_no_phase_and_state_module_does_not_import_the_trajectory():
    assert "phase" not in inspect.signature(StateMachine.update).parameters
    assert "phase" not in inspect.signature(classify).parameters
    tree = ast.parse(Path(state_module.__file__).read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any("trajectory" in m or m.startswith("world") for m in imported), imported
    assert STATE_PARAMS == CASE["expected_params"]

    assert min_dwell_frames(np.arange(CASE["samples"]) * CASE["period_s"]) == CASE["min_dwell"]
    assert min_dwell_frames(np.arange(CASE["samples"]) / CASE["camera_fps"]) == CASE["camera_dwell"]
    assert set(IS_V2_CONTACT_MODE.values()) <= {"no_contact", "approach", "loading", "hold", "sliding", "unloading"}


def test_g29_state_sequence_on_every_run(runs):
    for name, world, record, field, sig, phases in runs:
        states = classify(sig["contact"], sig["gap"], sig["vn"], sig["vt"])
        result = g29_state_sequence(record, states, phases, sig, g25=g25_gap_mesh_matches_layer1(world, record))
        assert result["status"] == "pass", (name, result)
        expected = PRESS_SEQUENCE if phases is PHASES else \
            PRESS_SEQUENCE[:4] + ["sliding", "holding"] + PRESS_SEQUENCE[4:]
        assert result["sequence"] == expected, (name, result["sequence"])


def test_g29_lateral_motion_injected_into_the_hold_fails(runs):
    """Injected tangential motion during a hold must trigger the sliding classifier."""
    name, world, record, field, sig, phases = runs[CASE["flat_case"]]
    hold = record.phase == PHASES.index("hold")
    vt = np.where(hold, CASE["sliding_speed_mps"], sig["vt"])
    states = classify(sig["contact"], sig["gap"], sig["vn"], vt)
    bad = g29_state_sequence(record, states, phases, sig)
    assert bad["status"] == "fail" and bad["mismatches"] > CASE["min_mismatches"] * min_dwell_frames(record.t_s)


def test_g29_fails_when_the_reference_gap_is_not_trusted(runs):
    name, world, record, field, sig, phases = runs[CASE["flat_case"]]
    states = classify(sig["contact"], sig["gap"], sig["vn"], sig["vt"])
    g25_bad = g25_gap_mesh_matches_layer1(world, record, R_override=runs[CASE["tilted_case"]][1].R)
    assert g25_bad["status"] == "fail"
    bad = g29_state_sequence(record, states, phases, sig, g25=g25_bad)
    assert bad["status"] == "fail" and "G25" in bad["reason"]


NOISE_FRAMES = CASE["noise_samples"]
NOISE_WARMUP = CASE["noise_warmup"]
NOISE_SEEDS = range(CASE["seed_count"])
NOISE_SIGMA_MPS = CASE["noise_sigma_mps"]
NO_HYSTERESIS = {**STATE_PARAMS, "vn_off_mps": STATE_PARAMS["vn_on_mps"], "vt_off_mps": STATE_PARAMS["vt_on_mps"],
                 "min_dwell_frames": 1}


def _noise_states(mean, seed, params):
    T = NOISE_FRAMES
    vn = np.full(T, mean) + np.random.default_rng(seed).normal(0, NOISE_SIGMA_MPS, T)
    out = classify(np.ones(T, bool), np.full(T, CASE["noise_gap_m"]), vn, np.zeros(T), params)
    return [s.normal_state for s in out][NOISE_WARMUP:]


def _segments(states):
    lengths, run = [], 1
    for a, b in zip(states[:-1], states[1:]):
        if a == b:
            run += 1
        else:
            lengths.append(run)
            run = 1
    lengths.append(run)
    return lengths[1:-1]                        # first and last segments are cut by the run bounds


def _flips(states):
    return sum(a != b for a, b in zip(states[:-1], states[1:]))


def test_g30a_every_inner_segment_lasts_min_dwell_and_no_hysteresis_fails():
    for mean in (0.0, -STATE_PARAMS["vn_on_mps"]):
        for seed in NOISE_SEEDS:
            segs = _segments(_noise_states(mean, seed, STATE_PARAMS))
            assert all(n >= CASE["min_dwell"] for n in segs), (mean, seed, segs)
    short = [min(_segments(_noise_states(-STATE_PARAMS["vn_on_mps"], seed, NO_HYSTERESIS)), default=99)
             for seed in NOISE_SEEDS]
    assert min(short) == 1                                                   # must-fail


def test_g30b_hysteresis_reduces_chatter_at_the_threshold_on_every_seed():
    mean = -STATE_PARAMS["vn_on_mps"]
    hyst = [_flips(_noise_states(mean, s, STATE_PARAMS)) for s in NOISE_SEEDS]
    none = [_flips(_noise_states(mean, s, NO_HYSTERESIS)) for s in NOISE_SEEDS]
    assert all(h < n for h, n in zip(hyst, none)), list(zip(hyst, none))

    hold = [_flips(_noise_states(0.0, s, STATE_PARAMS)) for s in NOISE_SEEDS]
    print(f"G30 diagnostic: mean 0 flips max {max(hold)}; threshold-mean flips median "
          f"{int(np.median(hyst))} vs {int(np.median(none))} without hysteresis")


def test_g31_events_on_every_press(runs):
    for name, world, record, field, sig, phases in runs:
        states = classify(sig["contact"], sig["gap"], sig["vn"], sig["vt"])
        result = g31_events(states, sig)
        assert result["status"] == "pass", (name, result)
        assert result["impacts"] == []
        assert result["onsets"][0] == int(np.argmax(record.commanded_gap_m < 0))


def test_g31_impact_detected_only_below_raised_speed_threshold():
    t = np.arange(CASE["impact_samples"])
    gap = CASE["impact_gap_m"] - CASE["impact_speed_mps"] * CASE["period_s"] * t
    vn = np.full(CASE["impact_samples"], -CASE["impact_speed_mps"])
    hits = [i for i, s in enumerate(classify(gap < 0, gap, vn, np.zeros(CASE["impact_samples"]))) if s.event_impact]
    assert hits == [int(np.argmax(gap < 0))]
    params = {**STATE_PARAMS, "v_impact_mps": CASE["changed_limit_mps"]}                             # must-fail
    assert not any(s.event_impact for s in classify(gap < 0, gap, vn, np.zeros(CASE["impact_samples"]), params))
