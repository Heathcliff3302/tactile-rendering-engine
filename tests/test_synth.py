import numpy as np

from episode_contract import Query
from synth import CLEAN, SynthConfig, make_dataset, simulate, synthetic_materials, synthetic_sensor
from synth.hertz_gel import _radial_fields, normal_contact
from synth.library import press_trajectory, stroke_trajectory
from episode_contract import ProbeGeometry
from tre_config import param

CASE = param("tests.synth")

MATERIALS = {m.material_id: m for m in synthetic_materials()}


def _query(material_id, action="press", **kw):
    sensor = synthetic_sensor()
    if action == "press":
        t, pos = press_trajectory(tuple(CASE["centre_m"]), kw.get("depth", CASE["press_depth_m"]))
    else:
        t, pos = stroke_trajectory(tuple(CASE["centre_m"]), kw.get("depth", CASE["stroke_depth_m"]),
                                   CASE["stroke_angle"], CASE["stroke_length_m"])
    return Query("q", action, MATERIALS[material_id], sensor, ProbeGeometry("sphere", CASE["probe_radius_m"]), t, pos)


def test_hertz_force_matches_closed_form_without_thin_layer():
    depth, radius, c = CASE["depth_m"], CASE["probe_radius_m"], CASE["compliance"]
    _, force, _ = normal_contact(depth, radius, c, 0.0, CASE["thickness_m"], thin_layer=False)
    assert np.isclose(force, 4 / 3 / c * np.sqrt(radius) * depth**1.5)


def test_thin_layer_only_stiffens():
    depths = np.linspace(CASE["min_depth_m"], CASE["max_depth_m"], CASE["samples"])
    _, soft, _ = normal_contact(depths, CASE["probe_radius_m"], CASE["compliance"], 0.0, CASE["thickness_m"], thin_layer=False)
    _, thin, _ = normal_contact(depths, CASE["probe_radius_m"], CASE["compliance"], 0.0, CASE["thickness_m"], thin_layer=True)
    assert np.all(thin >= soft) and np.all(np.diff(thin) > 0)


def test_depth_field_is_continuous_and_decays():
    a, depth = CASE["radial_distance_m"], CASE["radial_distance_m"]
    r = np.array([0.0, a * (1 - 1e-9), a * (1 + 1e-9), CASE["far_field_m"]])
    _, u_z = _radial_fields(r, a, depth, CASE["poisson_ratio"], CASE["thickness_m"], 0.0)
    assert np.isclose(u_z[0], depth)
    assert np.isclose(u_z[1], depth / 2) and np.isclose(u_z[2], depth / 2)
    assert np.isclose(u_z[3], depth * (4 / 3) * a / (np.pi * CASE["far_field_m"]), rtol=CASE["radial_tolerance"])


def test_no_force_before_contact():
    q = _query(CASE["hard_material"])
    out = simulate(q, CLEAN)
    above = q.probe_pos_m[:, 2] <= 0
    assert np.all(out["force_n"][above] == 0) and np.all(out["marker_disp_m"][above] == 0)


def test_softer_object_takes_more_of_the_indentation():
    hard = simulate(_query(CASE["hard_material"]), CLEAN)
    soft = simulate(_query(CASE["soft_material"]), CLEAN)
    assert soft["force_n"][:, 2].max() < hard["force_n"][:, 2].max()
    assert soft["depth_m"].max() < hard["depth_m"].max()


def test_stroke_respects_coulomb_limit():
    for mid in (CASE["hard_material"], CASE["slippery_material"], CASE["grippy_material"]):
        out = simulate(_query(mid, "stroke"), CLEAN)
        ft = np.hypot(out["force_n"][:, 0], out["force_n"][:, 1])
        mu_s = MATERIALS[mid].friction_static.value
        assert np.all(ft <= mu_s * out["force_n"][:, 2] + 1e-12)
        assert ft.max() > 0


def test_low_friction_slides_with_less_shear():
    ptfe = simulate(_query(CASE["slippery_material"], "stroke"), CLEAN)
    rubber = simulate(_query(CASE["grippy_material"], "stroke"), CLEAN)
    shear = lambda o: np.abs(o["marker_disp_m"]).max()
    assert shear(ptfe) < shear(rubber)


def test_dataset_is_labelled_and_reproducible():
    a = make_dataset(seed=CASE["seed"], presses_per_material=1, strokes_per_material=1)
    b = make_dataset(seed=CASE["seed"], presses_per_material=1, strokes_per_material=1)
    assert all(e.source == "synthetic" for e in a)
    np.testing.assert_array_equal(a[5].marker_disp_m, b[5].marker_disp_m)


def test_dropout_marks_invalid_markers():
    eps = make_dataset(presses_per_material=1, strokes_per_material=0,
                       materials=synthetic_materials()[:2], config=SynthConfig(marker_dropout=CASE["dropout"]))
    for e in eps:
        assert 0 < (~e.marker_valid).mean() < CASE["max_dropout"]
        assert np.all(np.isnan(e.marker_disp_m[~e.marker_valid]))
