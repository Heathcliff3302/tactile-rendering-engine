"""Contract fingerprints and the independent material reference table."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from episode_contract import contact_b, finger_probe, material_a, tactile_out
from episode_contract.material_a import (FINGER_SOURCE_IDS, SLOT_NAMES, VECTOR_SLOTS, MaterialA, SlotValue, given,
                                         not_applicable, unavailable)
from synth.library import HELDOUT_MATERIALS, REFERENCE_MATERIAL, synthetic_materials, synthetic_materials_a
from tre_config import param

CASE = param("tests.l3_w5_contracts")

FROZEN = {
    material_a: CASE["material_a_hash"],
    contact_b: CASE["contact_b_hash"],
    tactile_out: CASE["tactile_out_hash"],
    finger_probe: CASE["finger_probe_hash"],
}

# Independent reference. Each material row uses the column order defined below.
REFERENCE_TABLE = CASE["expected_material_table"]


REFERENCE_COLS = ("rigid", "E", "poisson_ratio", "damping_gain", "damping_rate_exponent", "recovery_time_s",
             "relaxation_fraction", "relaxation_time_s", "friction_static", "friction_kinetic",
             "slip_transition_velocity_mps", "roughness_ra_m", "roughness_wavelength_m")


@pytest.fixture(scope="module")
def materials():
    return {m.material_id: m for m in synthetic_materials_a()}


def test_l3_g10_four_schema_hashes_equal_the_frozen_constants():
    for module, frozen in FROZEN.items():
        assert module.compute_schema_hash() == module.SCHEMA_HASH == frozen, module.__name__


def test_swapping_two_slots_changes_the_hash():
    spec = material_a.schema_spec()
    spec["slots"][1], spec["slots"][2] = spec["slots"][2], spec["slots"][1]
    assert material_a.compute_schema_hash(spec) != material_a.SCHEMA_HASH


def test_altered_reference_speed_changes_the_hash():
    spec = material_a.schema_spec()
    spec["constants"]["V_REF_MPS"] = CASE["changed_speed_mps"]
    assert material_a.compute_schema_hash(spec) != material_a.SCHEMA_HASH


def test_any_contract_change_changes_its_hash():
    spec = contact_b.schema_spec()
    spec["columns"][3]["no_contact"] = "value"                      # r_eq null read as a value
    assert contact_b.compute_schema_hash(spec) != contact_b.SCHEMA_HASH
    spec = tactile_out.schema_spec()
    spec["n_markers"] = tactile_out.N_MARKERS - 1
    assert tactile_out.compute_schema_hash(spec) != tactile_out.SCHEMA_HASH
    spec = copy.deepcopy(finger_probe.schema_spec())
    spec["constants"]["viscoelastic"]["tau_s"] = CASE["changed_tau_s"]
    assert finger_probe.compute_schema_hash(spec) != finger_probe.SCHEMA_HASH
    spec = material_a.schema_spec()
    spec["slots"][1]["encoding"] = {"kind": "linear"}               # encoding description is hashed
    assert material_a.compute_schema_hash(spec) != material_a.SCHEMA_HASH


def test_identifiability_is_not_hashed():
    assert "identifiability" not in str(material_a.schema_spec()).lower()
    assert set(material_a.IDENTIFIABILITY) == set(VECTOR_SLOTS)


def test_material_table_and_encoded_views(materials):
    assert len(materials) == CASE["material_count"]
    assert material_a.N_VECTOR == CASE["vector_count"]
    assert len(SLOT_NAMES) == CASE["slot_count"]
    for m in materials.values():
        vec, avail, appl = m.to_arrays()
        assert vec.shape == avail.shape == appl.shape == (CASE["vector_count"],)
        assert np.all(vec[~avail] == 0) and np.all(avail <= appl)
        assert MaterialA.from_dict(m.to_dict()) == m                       # round trip, re-validated
    assert REFERENCE_MATERIAL in materials and REFERENCE_MATERIAL not in HELDOUT_MATERIALS
    assert set(HELDOUT_MATERIALS) <= set(materials)


def test_frozen_table_matches_independent_reference(materials):
    rows = [r.split() for r in REFERENCE_TABLE.strip().splitlines()]
    assert [r[0] for r in rows] == list(materials)
    for row in rows:
        m = materials[row[0]]
        cells = dict(zip(REFERENCE_COLS, row[1:]))
        assert m.slots["rigid"] == SlotValue("given", cells["rigid"] == "T", "synthetic")
        if cells["E"] == "na":
            assert m.slots["compliance_pa_inv"].status == "not_applicable"
        else:
            E, nu = float(cells["E"]), float(cells["poisson_ratio"])
            assert m.slots["compliance_pa_inv"].value == pytest.approx((1 - nu ** 2) / E, rel=1e-15)
        for name in REFERENCE_COLS[2:]:
            sv, cell = m.slots[name], cells[name]
            if cell == "na":
                assert sv.status == "not_applicable" and sv.value is None, (row[0], name)
            elif cell == "una":
                assert sv.status == "unavailable" and sv.value is None, (row[0], name)
            else:
                assert sv.status == "given" and sv.value == float(cell), (row[0], name, sv)
        assert all(sv.provenance in ("synthetic", None) for sv in m.slots.values())
    assert materials[CASE["reference_material"]].get("recovery_time_s") >= CASE["min_recovery_s"]
    assert min(m.get("recovery_time_s") for m in materials.values() if m.get("recovery_time_s")) >= CASE["min_recovery_s"]


def _ref(materials):
    return materials[REFERENCE_MATERIAL]


def _with(m, **slots):
    s = dict(m.slots)
    s.update(slots)
    return s


def test_unavailable_written_as_zero_is_refused(materials):
    m = materials[CASE["missing_slip_material"]]                                         # v_s unavailable
    with pytest.raises(ValueError, match="unavailable_or_na_with_value"):
        MaterialA(m.material_id, m.name, _with(m, slip_transition_velocity_mps=SlotValue("unavailable", 0.0)))


def test_alpha_na_while_beta_positive_is_refused(materials):
    m = _ref(materials)
    with pytest.raises(ValueError, match="na_rule_mismatch"):
        MaterialA(m.material_id, m.name, _with(m, damping_rate_exponent=not_applicable()))


def test_alpha_given_while_beta_zero_is_refused(materials):
    m = materials[CASE["no_damping_material"]]
    with pytest.raises(ValueError, match="na_rule_mismatch"):
        MaterialA(m.material_id, m.name, _with(m, damping_rate_exponent=given(CASE["invalid_damping"])))


def test_finger_prefix_is_refused(materials):
    m = _ref(materials)
    with pytest.raises(ValueError, match="finger_reserved_prefix"):
        MaterialA("finger_gel", "finger gel", dict(m.slots))


def test_finger_constant_passed_off_as_literature_is_refused(materials):
    m = _ref(materials)
    bad = given(CASE["wrong_source"], "literature", "probe parameter", source_id=FINGER_SOURCE_IDS[0])
    with pytest.raises(ValueError, match="finger_source_as_literature"):
        MaterialA(m.material_id, m.name, _with(m, recovery_time_s=bad))


def test_kinetic_above_static_is_refused(materials):
    m = _ref(materials)
    with pytest.raises(ValueError, match="out_of_range"):
        MaterialA(m.material_id, m.name, _with(m, friction_kinetic=given(CASE["invalid_kinetic"])))


def test_mu_k_is_not_bounded_by_an_unavailable_mu_s(materials):
    m = _ref(materials)
    a = MaterialA(m.material_id, m.name, _with(m, friction_static=unavailable("synthetic"),
                                               friction_kinetic=given(CASE["kinetic"])))
    assert a.get("friction_static") is None and a.get("friction_kinetic") == CASE["kinetic"]
    with pytest.raises(ValueError, match="out_of_range"):
        MaterialA(m.material_id, m.name, _with(m, friction_static=unavailable("synthetic"),
                                               friction_kinetic=given(CASE["out_of_range"])))


def test_other_load_time_rejections(materials):
    m = _ref(materials)
    cases = {
        "given_without_value": dict(poisson_ratio=SlotValue("given", None, "synthetic")),
        "unit_mismatch": dict(rigid=given(CASE["invalid_boolean"])),
        "out_of_range": dict(poisson_ratio=given(CASE["bad_poisson"])),
        "reserved_with_value": dict(vibration_reserved=SlotValue("reserved", CASE["reserved_value"])),
        "bad_provenance": dict(poisson_ratio=given(CASE["poisson"], "guess")),
    }
    for rule, slots in cases.items():
        with pytest.raises(ValueError, match=rule):
            MaterialA(m.material_id, m.name, _with(m, **slots))
    missing = dict(m.slots)
    del missing["roughness_ra_m"]
    with pytest.raises(ValueError, match="unknown_or_missing_slot"):
        MaterialA(m.material_id, m.name, missing)


def test_from_material_card_never_fills_damping_with_zero():
    for card in synthetic_materials():
        a = material_a.from_material_card(card)
        for name in ("damping_gain", "recovery_time_s", "relaxation_fraction", "relaxation_time_s",
                     "slip_transition_velocity_mps", "roughness_wavelength_m"):
            assert a.slots[name].status == "unavailable", (card.material_id, name)
        assert a.get("rigid") == card.rigid and a.get("friction_static") == card.friction_static.value
        if card.rigid:
            assert a.slots["compliance_pa_inv"].status == "not_applicable"
        else:
            assert a.get("compliance_pa_inv") == pytest.approx(card.compliance)


def test_contact_b_columns_and_null_rules():
    assert contact_b.N_COLUMNS == CASE["n_columns"]
    frames = {
        "frame": [0, 1, 2],
        "footprint_m2": CASE["footprint_m2"], "area_gel_m2": CASE["area_m2"],
        "indentation_nominal_m": CASE["indentation_m"], "r_eq_m": [np.nan, CASE["r_eq_m"], np.nan],
        "vn_mps": CASE["normal_mps"], "vt_speed_mps": [np.nan, 0.0, CASE["tangent_mps"]],
        "contact_present": [False, True, True], "normal_state": ["approaching", "pressing", "holding"],
        "tangential_state": [None, "static", "sliding"], "view_truncated": [False, False, True],
        "state": ["approaching", "pressing", "sliding"],                  # the derived column is not read
    }
    b, avail = contact_b.from_frame_table(frames)
    names = contact_b.COLUMN_NAMES
    col = {n: i for i, n in enumerate(names)}
    assert b.shape == avail.shape == (3, CASE["n_columns"])
    assert not avail[0, col["r_eq_m"]] and not avail[2, col["r_eq_m"]] and avail[1, col["r_eq_m"]]
    assert not avail[0, col["vt_speed_mps"]] and b[0, col["vt_speed_mps"]] == 0.0       # null -> unavailable
    onehot = b[:, [col[f"normal_state_{s}"] for s in contact_b.NORMAL_STATES]]
    np.testing.assert_array_equal(onehot.sum(1), 1)
    assert b[2, col["normal_state_holding"]] == 1 and b[2, col["tangential_sliding"]] == 1
    assert b[0, col["tangential_sliding"]] == 0 and avail[0, col["tangential_sliding"]]
    bad = dict(frames, footprint_m2=[np.nan, *CASE["footprint_m2"][1:]])                 # a value column with a null
    with pytest.raises(ValueError, match="null"):
        contact_b.from_frame_table(bad)


def test_contact_b_on_a_layer2_ball_record():
    from contact_field.run import default_grid, run_scenario
    from world.scenarios import BallPressScenario, PressProgram

    _, _, field = run_scenario(BallPressScenario(CASE["angle_deg"], PressProgram(depth_m=CASE["probe_depth_m"])),
                                                  default_grid(param("geometry.grid.binning")))
    fr = field.tables["frames"]
    b, avail = contact_b.from_frame_table(fr)
    col = {n: i for i, n in enumerate(contact_b.COLUMN_NAMES)}
    contact = np.asarray(fr["contact_visible"], bool)
    assert not avail[~contact, col["r_eq_m"]].any() and avail[contact, col["r_eq_m"]].all()
    assert not avail[~contact, col["vt_speed_mps"]].any()
    np.testing.assert_allclose(b[contact, col["r_eq_m"]], fr["r_eq_m"][contact])


def test_tactile_out_shapes():
    T, M = CASE["frames"], tactile_out.N_MARKERS
    ok = dict(t_s=np.arange(T) / CASE["fps"], force_body_n=np.zeros((T, 3)), force_contact_n=np.full((T, 3), np.nan),
              marker_disp_px=np.zeros((T, M, 2)), marker_valid=np.ones((T, M), bool),
              marker_disp_surface_m=np.zeros((T, M, 3)))
    out = tactile_out.TactileOut(**ok)
    assert np.isnan(out.fn).all()
    with pytest.raises(ValueError, match="marker_disp_px"):
        tactile_out.TactileOut(**dict(ok, marker_disp_px=np.zeros((T, tactile_out.N_MARKERS - 1, 2))))
    half = ok["force_contact_n"].copy()
    half[0, 0] = CASE["nonfinite_counterexample"]
    with pytest.raises(ValueError, match="all NaN"):
        tactile_out.TactileOut(**dict(ok, force_contact_n=half))


def test_finger_probe_constants():
    c = finger_probe.CONSTANTS
    assert finger_probe.static_force_n(c["static_stiffness"]["d0_m"]) == pytest.approx(CASE["scale_n"] * (np.e - 1))
    d = np.linspace(0, CASE["depth_limit_m"], CASE["samples"])
    np.testing.assert_allclose(finger_probe.static_displacement_m(finger_probe.static_force_n(d)), d, atol=1e-15)
    assert finger_probe.slow_relaxation(0.0) == 1.0
    assert finger_probe.slow_relaxation(CASE["limit_s"]) == pytest.approx(1 - CASE["fast_decay"] - CASE["slow_decay"])
    assert c["viscoelastic"]["tau_s"] == CASE["tau_s"] and c["delays"]["image_s"] == CASE["image_delay_s"]
    assert finger_probe.SOURCE_ID in FINGER_SOURCE_IDS
