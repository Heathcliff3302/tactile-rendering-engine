"""S2-r3 mechanics on training examples and acceptance of the sealed public report."""
import ast
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmark import l3_metrics as M
from benchmark.provenance import bind, digest, read
from benchmark.run_m0prime import EPISODES, HELDOUT_MATERIALS, REPORT as R2_REPORT
from contact_field import points
from episode_contract import EpisodeV2
from forward_models.analytic_ab import analytic_fn
from forward_models.l3_models import SynthOracle3
from tools import s2r3_score as score
from tools.s2_direction import body_check
from tools.s2_models import AnalyticR2, ResidualR2, UnloadR2
from tools.s2_score import marker_variant
from tools.s2r3_models import (FEATURES, ResidualR3, designs, fixed_optics, inject_release,
                               release_mask, stretch_history)
from tre_config import param

CASE = param("tests.s2_r3")

MATRIX = EPISODES.parent / "matrix.json"
REPORT = EPISODES.parent.parent / "s2-r3" / "m0prime_report.json"


def test_r3_preserves_gate_expressions_and_thresholds():
    def assignments(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        return [ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]).startswith(
                    ("gates", "unload_ratio", "all_ratio", "g11_", "g12_", "(G11_PX"))]

    project = Path(__file__).resolve().parents[1]
    frozen = assignments(project / "benchmark/run_m0prime.py")
    assert len(frozen) >= 15
    assert assignments(project / "tools/s2r3_score.py") == frozen


@pytest.fixture(scope="module")
def examples():
    if not MATRIX.is_file():
        pytest.skip("S2 training matrix not generated")
    return [EpisodeV2.load(EPISODES / name) for name in CASE["examples"]]


def test_g9_changes_only_visible_release_fn_and_reprojects_body(examples):
    base = AnalyticR2()
    with fixed_optics():
        for ep in examples[:2]:
            q = ep.query()
            frames = base._record(q)[0]
            clean = SynthOracle3().predict(q)
            before = deepcopy(clean)
            analytic = base.predict(q)
            legacy = UnloadR2().predict(q)
            injected = inject_release(q, clean, frames)
            nominal = M.state_mask(ep, "releasing")
            visible = nominal & np.isfinite(before.fn)
            assert visible.any() and np.any(before.fn[visible] > 0)
            if ep.action_type == "press":
                assert (nominal & ~visible).any()  # subpixel overlap without a contact basis
            for original, changed in ((before, injected), (analytic, legacy)):
                np.testing.assert_array_equal(release_mask(q, original), visible)
                expected = original.force_contact_n.copy()
                expected[visible, 0] *= CASE["release_scale"]
                np.testing.assert_array_equal(changed.force_contact_n, expected)
                assert body_check(q, changed, frames) < 1e-9
                for field in ("marker_valid", "marker_disp_px", "marker_disp_surface_m"):
                    np.testing.assert_array_equal(getattr(changed, field), getattr(original, field))

            np.testing.assert_allclose(legacy.force_body_n[~visible], analytic.force_body_n[~visible],
                                       atol=1e-12, rtol=0)
            np.testing.assert_array_equal(injected.force_body_n[~visible], before.force_body_n[~visible])
            assert not np.allclose(injected.fn[visible], legacy.fn[visible])
            for key, value in vars(before).items():
                np.testing.assert_array_equal(getattr(clean, key), value)


def test_fixed_optics_matches_uncached_and_restores_on_error(examples):
    original = points.camera_frame_body
    q = examples[1].query()
    base = AnalyticR2()
    uncached = base.predict(q)
    with pytest.raises(RuntimeError, match="interrupted"):
        with fixed_optics():
            assert points.camera_frame_body() is points.camera_frame_body()
            cached = base.predict(q)
            for key, value in vars(uncached).items():
                np.testing.assert_array_equal(getattr(cached, key), value)
            raise RuntimeError("interrupted")
    assert points.camera_frame_body is original


def test_travel_stops_on_hold_and_resets_at_separation():
    case = CASE["travel"]
    t = np.asarray(case["t_s"])
    speed = np.asarray(case["speed"])
    contact = np.asarray(case["contact"], dtype=bool)
    np.testing.assert_array_equal(stretch_history(t, speed, contact), case["expected"])


@pytest.mark.parametrize("axis", [0, 1])
def test_signed_camera_features_follow_the_record(examples, axis, monkeypatch):
    ep = examples[axis + 1]
    q = ep.query()
    base = AnalyticR2()
    fields = designs(q, base)
    moving = M.state_mask(ep, "sliding")
    assert moving.any()
    rotation = Rotation.from_quat(q.pose_body[:, 3:], scalar_first=True).as_matrix()
    camera_axes = rotation @ points.camera_frame_body()[1][:, :2]
    direction = camera_axes[moving, axis, :]
    np.testing.assert_allclose(fields["direction"][moving, :2], direction, atol=1e-12)
    load = analytic_fn(q)[moving] * q.a.get("friction_kinetic")
    for key in ("friction", "shear"):
        np.testing.assert_allclose(fields[key][moving, :2], direction * load[:, None], atol=1e-12)

    frames, grid, meta = base._record(q)
    reverse = dict(meta, stroke_direction_world=-np.eye(3)[axis])
    monkeypatch.setattr(base, "_record", lambda query: (frames, grid, reverse))
    reversed_fields = designs(q, base)
    for key in FEATURES:
        assert np.isfinite(fields[key]).all() and np.any(fields[key][:, 2:])
        np.testing.assert_array_equal(reversed_fields[key], -fields[key])
        np.testing.assert_array_equal(fields[key][~M.contact_mask(ep)], 0)


@pytest.fixture(scope="module")
def fitted(examples):
    old, new = ResidualR2(), ResidualR3("shear")
    with fixed_optics():
        old.fit(examples)
        new.fit(examples)
    return old, new


def test_only_coefficient_features_change_and_prediction_needs_no_labels(fitted, examples, monkeypatch):
    old, new = fitted
    assert old.marker_k == new.marker_k == new.marker_k_rule > 0
    for key in ("w", "mean", "scale", "marker_mean", "marker_basis", "marker_const"):
        np.testing.assert_allclose(getattr(new, key), getattr(old, key), atol=1e-12)
    assert new.w_marker.shape == (4, new.marker_k)

    def forbidden(*args, **kwargs):
        pytest.fail("prediction must use the query, without loading targets or calling the oracle")

    monkeypatch.setattr(EpisodeV2, "load", forbidden)
    monkeypatch.setattr(SynthOracle3, "predict", forbidden)
    with fixed_optics():
        for ep in examples:
            q = ep.query()
            anonymous = replace(q, episode_id="hidden", a=replace(q.a, material_id="hidden", name="hidden"))
            assert not hasattr(anonymous, "out")
            previous, current = old.predict(q), new.predict(q)
            for key in ("force_contact_n", "force_body_n"):
                np.testing.assert_array_equal(getattr(current, key), getattr(previous, key))
            blind = new.predict(anonymous)
            for key, value in vars(current).items():
                np.testing.assert_array_equal(getattr(blind, key), value)


def test_r3_marker_counterexamples(fitted, examples):
    _, model = fitted
    press, stroke = examples[:2]
    with fixed_optics():
        q = stroke.query()
        ref = model.base.predict(q)
        zero = marker_variant(model, w_marker=None).predict(q)
        const = marker_variant(model, w_marker=None, marker_use_constant=True).predict(q)
        active = model.predict(q)
        for key in ("marker_disp_px", "marker_disp_surface_m"):
            np.testing.assert_array_equal(getattr(zero, key), getattr(ref, key))
        contact = M.contact_mask(stroke)
        correction = (const.marker_disp_px - ref.marker_disp_px)[contact]
        np.testing.assert_allclose(correction - correction[0], 0, atol=1e-12)
        assert np.any(correction) and not np.allclose(active.marker_disp_px, const.marker_disp_px)
        np.testing.assert_array_equal(active.marker_disp_px[~contact], ref.marker_disp_px[~contact])

        q = press.query()
        ref, normal = model.base.predict(q), model.predict(q)
        forced = marker_variant(model, marker_on_any_action=True).predict(q)
        for key in ("marker_disp_px", "marker_disp_surface_m"):
            np.testing.assert_array_equal(getattr(normal, key), getattr(ref, key))
        assert M.evaluate(press, normal)["marker_rmse_px"] <= CASE["press_limit"]
        assert M.evaluate(press, forced)["marker_rmse_px"] > CASE["press_limit"]


@pytest.fixture(scope="module")
def reports():
    if not REPORT.is_file() and not (MATRIX.is_file() and R2_REPORT.is_file()):
        pytest.skip("S2 reports not generated in this checkout")
    assert REPORT.is_file(), f"Missing S2-r3 delivery for the sealed S2-r2 matrix: {REPORT}"
    assert REPORT == score.REPORT
    fp = read(MATRIX)["fingerprint"]
    return bind(read(R2_REPORT), fp), bind(read(REPORT), fp)


def test_r3_report_binds_training_selection_matrix_g6_and_scorer(reports):
    old, new = reports
    fp = new["dataset"]
    assert old["scorer"] == "S2-r2" and new["scorer"] == "S2-r3"
    assert new["episodes"] == fp["episodes"] == CASE["episodes"] and old["splits"] == new["splits"]
    g6 = bind(read(MATRIX.parent / "g6_report.json"), fp)
    assert new["g6_digest"] == old["g6_digest"] == g6["result_digest"]
    revision = score.version()
    choice = score.selection_for(revision)
    assert choice["matrix_sha256"] == fp["sha256"]
    assert new["scoring_files"] == revision
    assert new["selection_digest"] == choice["digest"]
    assert new["revision"] == digest([fp, revision, choice["digest"]])
    assert new["feature"] == choice["selected"] == min(FEATURES, key=choice["pooled_px"].get)
    train = [name for name, _ in read(MATRIX)["spec"]["order"]
             if name.split("__")[0] not in HELDOUT_MATERIALS]
    assert len(train) == choice["training_episodes"] == CASE["training"]
    assert choice["strokes"] == sorted(name for name in train if "__ballstroke_" in name)
    assert sorted(f["excluded"] for f in choice["folds"]) == sorted({name.split("__")[0] for name in train})
    assert max(new["body_error_max_n"].values()) < 1e-9
    assert len(new["gates"]) == 12 and all(new["gates"].values())


def test_r3_report_g9_controls_and_unchanged_fn_and_marker_basis(reports):
    old, new = reports
    g9 = new["g9"]
    assert g9["carrier"] == SynthOracle3.model_id and g9["factor"] == CASE["release_scale"]
    counts = g9["frames"]
    assert 0 < counts["changed"] <= counts["releasing"] < counts["pooled"]
    assert counts["nominal_invisible"] > 0
    oracle = new["results"][g9["carrier"]]
    for key in ("analytic", "unmodified", "injected"):
        control = g9[key]
        release = control["release_rmse_n"] / oracle["fn_releasing_rmse_n"]
        pooled = control["all_rmse_n"] / oracle["fn_all_rmse_n"]
        assert control["unload_vs_all"] == pytest.approx([release, pooled])
        assert control["passed"] == (release >= 3 and release > pooled)
    assert g9["analytic"]["unload_vs_all"] == pytest.approx(old["wiring"]["unload_vs_all"])
    assert g9["analytic"]["passed"] is False
    assert g9["unmodified"]["unload_vs_all"] == [1, 1]
    assert g9["injected"]["passed"] is new["gates"]["L3-G9_unload_visible"] is True
    assert g9["injected"]["unload_vs_all"] == new["wiring"]["unload_vs_all"]

    for key, value in old["results"][ResidualR2.model_id].items():
        if key.startswith("fn_"):
            assert new["results"][ResidualR3.model_id][key] == pytest.approx(value, abs=1e-12)
    marker = new["marker"]
    assert marker["basis"] == pytest.approx(old["marker"]["basis"], abs=1e-12)
    assert marker["thresholds_px"] == CASE["thresholds"]
    assert marker["stroke"]["zero_coef"] == marker["stroke"]["baseline"]
    assert marker["press"]["candidate"] == marker["press"]["baseline"]
    assert marker["must_fail"] == {"zero_coef_returns_to_baseline": True,
                                   "constant_coef_misses_g11": True,
                                   "stroke_on_press_breaks_g12": True}
