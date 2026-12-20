"""G6 material sensitivity and single-property and collinearity controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.l3_gates import JOINT_STATUS, SINGLE, STRONG, WEAK, g6
from contact_field.run import default_grid
from synth.layer3_gen import GenConfig, build_kinematics, stroke_scenarios
from synth.library import REFERENCE_MATERIAL, synthetic_materials_a
from world.scenarios import BallPressScenario, PressProgram
from tre_config import param

CASE = param("tests.l3_g6")

REPORT = Path(__file__).resolve().parents[1] / "experiments" / "layer3" / "g6_report.json"


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    grid = default_grid(param("geometry.grid.binning"))
    root = tmp_path_factory.mktemp("g6")
    presses = [BallPressScenario(CASE["angle_deg"], PressProgram(depth_m=d, press_rate_mps=CASE["speed_mps"],
                                                                   hold_s=CASE["hold_s"]))
               for d in CASE["depths_m"]]
    stroke = [s for s in stroke_scenarios() if s.direction_world == (1.0, 0.0, 0.0)][0]
    kins_p = [build_kinematics(s, grid, root) for s in presses]
    kins_s = [build_kinematics(stroke, grid, root)]
    ref = next(a for a in synthetic_materials_a() if a.material_id == REFERENCE_MATERIAL)
    return kins_p, kins_s, ref


def test_structure_only_strong_slots_are_gated(matrix):
    kp, ks, ref = matrix
    r = g6(kp, ks, ref)
    assert list(r["gated_slots"]) == list(STRONG) and list(r["report_only_slots"]) == list(WEAK)
    assert JOINT_STATUS == "report_only" and r["joint"]["status"] == "report_only"
    for slot in STRONG:
        assert r["single"][slot]["status"] in ("pass", "fail") and r["single"][slot]["gated"]
    for slot in WEAK:
        assert r["single"][slot]["status"] == "report_only" and not r["single"][slot]["gated"]
    assert set(r["single"]) == {s[0] for s in SINGLE}


def test_ignoring_a_strong_slot_drives_its_ratio_to_zero(matrix):
    """Instrument test 1: every strong slot's ratio collapses when the generator ignores that slot."""
    kp, ks, ref = matrix
    base = g6(kp, ks, ref)
    for slot in STRONG:
        assert base["single"][slot]["ratio_sigma"] > CASE["min_signal"]           # it has signal to begin with
        r = g6(kp, ks, ref, GenConfig(noise=False, ignore_slot=slot))
        assert r["single"][slot]["ratio_sigma"] < CASE["max_residual"], slot
        assert r["single"][slot]["status"] == "fail", slot


def test_collinear_tau_collapses_the_smallest_singular_value(matrix):
    """Instrument test 2: the joint check measures collinearity, not just column scale."""
    kp, ks, ref = matrix
    normal = g6(kp, ks, ref)["joint"]["min_singular"]
    col = g6(kp, ks, ref, GenConfig(noise=False, collinear_tau=True))["joint"]["min_singular"]
    assert normal > 0
    assert col <= CASE["min_drop"] * normal, (normal, col)


@pytest.mark.skipif(not REPORT.exists(), reason="full G6 report not generated in this checkout")
def test_delivered_numbers_match_current_record_replay():
    from synth.layer3_gen import load_kinematics, press_scenarios, kinematic_name

    records = REPORT.parent / "records"
    press = [load_kinematics(records / kinematic_name(s)) for s in press_scenarios()]
    stroke = [load_kinematics(records / kinematic_name(s)) for s in stroke_scenarios()]
    assert (len(press), len(stroke)) == tuple(CASE["action_counts"])
    material = next(a for a in synthetic_materials_a() if a.material_id == REFERENCE_MATERIAL)
    current = g6(press, stroke, material)
    rep = json.loads(REPORT.read_text(encoding="utf-8"))["g6"]
    assert rep["status"] == "pass"
    for slot in STRONG:
        value = current["single"][slot]["ratio_sigma"]
        assert rep["single"][slot]["ratio_sigma"] == pytest.approx(value, rel=CASE["report_rel"]), slot
        assert rep["single"][slot]["status"] == "pass"
    for slot in WEAK:
        value = current["single"][slot]["ratio_sigma"]
        assert rep["single"][slot]["ratio_sigma"] == pytest.approx(value, rel=CASE["report_rel"]), slot
        assert rep["single"][slot]["status"] == "report_only"
    assert rep["joint"]["min_singular"] == pytest.approx(current["joint"]["min_singular"], rel=CASE["report_rel"])
    assert rep["joint"]["status"] == "report_only"

    assert rep["single"]["recovery_time_s"]["per_depth"][CASE["shallow_key"]]["ratio_sigma"] < CASE["max_shallow"]
    assert rep["single"]["recovery_time_s"]["per_depth"][CASE["deep_key"]]["ratio_sigma"] > CASE["min_deep"]
