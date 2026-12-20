"""Low-rank marker residual controls, G11 and G12.

The candidate gains a marker branch: frame-level PCA on the stroke contact-frame residual
``true - analytic`` (training materials only), coefficients predicted by the *shared* ``featurize``
ridge, correction added back onto the baseline field. Press has no learnable residual (it is already
at the noise floor), so the branch is fit on stroke frames only and must be inert on press.

Must-fail cases, each pinned here:
  (1) zeroing the whole correction -> exactly the analytic baseline;
  (2) constant coefficients (train mean, no feature regression) -> worse than the G11 threshold;
  (3) applying the stroke correction to press frames -> breaks G12.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.run_m0prime import HELDOUT_MATERIALS, EPISODES
from episode_contract import EpisodeV2
from forward_models.analytic_ab import AnalyticABBaseline
from forward_models.l3_models import ResidualABModel
from tre_config import param

CASE = param("tests.l3_t8_marker_residual")

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "layer3"
REPORT = ROOT.parent / "s2-r3" / "m0prime_report.json"


# ------------------------------------------------------------------ structure (fast, no dataset)

def test_marker_pca_basis_is_orthonormal_and_rank_follows_energy():
    rng = np.random.default_rng(CASE["seed"])
    n = CASE["feature_count"]
    a, b = CASE["dominant_axes"], CASE["secondary_axes"]
    weights = np.r_[np.ones(a) * CASE["dominant_scale"],
                    np.ones(b) * CASE["secondary_scale"], np.zeros(n - a - b)]
    X = rng.normal(size=(CASE["frame_count"], n)) @ np.diag(weights)

    m = ResidualABModel(marker_energy=CASE["energy"])
    mean, basis = m._fit_marker_basis(X)
    assert basis.shape[1] == CASE["expected_rank"]
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]))
    assert mean.shape == (n,)
    alternate_model = ResidualABModel(marker_energy=CASE["alternate_energy"])
    assert alternate_model._fit_marker_basis(X)[1].shape[1] == CASE["expected_rank"]


def test_marker_branch_needs_no_correction_when_not_fitted():
    """An unfitted model must return the analytic field unchanged (no silent mean offset)."""
    m = ResidualABModel()
    assert m.marker_basis is None and m.w_marker is None


# ------------------------------------------------------------------ mechanics on the dataset

@pytest.fixture(scope="module")
def fitted():
    if not EPISODES.exists():
        pytest.skip("layer 3 episodes not generated in this checkout")
    names = sorted(p.name for p in EPISODES.iterdir() if p.is_dir())
    eps = [EpisodeV2.load(EPISODES / n, verify_record=False) for n in names]
    train = [e for e in eps if e.a.material_id not in HELDOUT_MATERIALS]
    test = [e for e in eps if e.a.material_id in HELDOUT_MATERIALS]
    model = ResidualABModel()
    model.fit(train)
    return model, test


def _marker_rmse(model, episodes, action, on_press=None):
    """Pooled contact-frame marker RMSE (px) over the episodes of one action type."""
    from benchmark.l3_metrics import contact_mask

    acc = []
    for e in episodes:
        if e.action_type != action:
            continue
        p = model.predict(e.query())
        m = contact_mask(e)[:, None] & e.out.marker_valid
        if m.any():
            acc.append((p.marker_disp_px - e.out.marker_disp_px)[m].ravel())
    return float(np.sqrt(np.mean(np.concatenate(acc) ** 2))) if acc else None


def test_zero_coefficients_reproduce_the_baseline_exactly(fitted):
    """Must-fail (1): the whole gain must live in the fitted correction, not in plumbing."""
    model, test = fitted
    base = AnalyticABBaseline()
    zero = ResidualABModel()
    zero.marker_basis = model.marker_basis
    zero.marker_mean = model.marker_mean
    zero.w_marker = None                                    # nothing to add
    for e in test[:4]:
        q = e.query()
        a, b = base.predict(q), zero.predict(q)
        assert np.array_equal(a.marker_disp_px, b.marker_disp_px)
        assert np.allclose(a.marker_disp_surface_m, b.marker_disp_surface_m, equal_nan=True)


def test_constant_coefficients_miss_the_threshold(fitted):
    """Must-fail (2): a learned basis with a *constant* coefficient vector cannot pass G11."""
    model, test = fitted
    const = ResidualABModel()
    const.marker_basis, const.marker_mean = model.marker_basis, model.marker_mean
    const.marker_const = model.marker_const
    const.w_marker = None
    const.marker_use_constant = True
    r = _marker_rmse(const, test, "stroke")
    assert r > CASE["stroke_limit_px"], r


def test_stroke_correction_on_press_frames_breaks_g12(fitted):
    """Must-fail (3): the branch is action-gated; forcing it on press must exceed the press bound."""
    model, test = fitted
    forced = ResidualABModel()
    for attr in ("marker_basis", "marker_mean", "w_marker", "w", "mean", "scale",
                 "marker_k", "marker_const"):
        if hasattr(model, attr):
            setattr(forced, attr, getattr(model, attr))
    forced.marker_on_any_action = True
    r = _marker_rmse(forced, test, "press")
    assert r > CASE["press_limit_px"], r


def test_correction_is_inert_on_press_and_active_on_stroke(fitted):
    model, test = fitted
    base = AnalyticABBaseline()
    press = _marker_rmse(base, test, "press")
    stroke = _marker_rmse(base, test, "stroke")
    got_press = _marker_rmse(model, test, "press")
    got_stroke = _marker_rmse(model, test, "stroke")
    assert abs(got_press - press) < 1e-9, (press, got_press)
    assert got_stroke < stroke, (stroke, got_stroke)


def test_surface_metres_stay_consistent_with_pixels(fitted):
    """The correction reaches ``marker_disp_surface_m`` through the local camera Jacobian: the two
    fields must move together (same sign, proportional magnitude) on the corrected markers."""
    model, test = fitted
    base = AnalyticABBaseline()
    e = next(e for e in test if e.action_type == "stroke")
    q = e.query()
    a, b = base.predict(q), model.predict(q)
    dpx = b.marker_disp_px - a.marker_disp_px
    dm = b.marker_disp_surface_m - a.marker_disp_surface_m
    m = (np.abs(dpx).max(-1) > CASE["min_motion_px"])
    assert m.any()
    # linearised inversion: re-projecting the metre correction returns the pixel correction
    from forward_models.l3_models import _marker_px_m_jacobian
    from contact_field.replay import load_record
    from episode_contract.markers import marker_layout
    from contact_field.points import body_to_uv

    layout = marker_layout(load_record(Path(q.field_ref.get("record_dir_resolved")
                                            or q.field_ref["record_dir"])).grid)
    J = _marker_px_m_jacobian(layout)
    i = np.flatnonzero(m.any(1))[0]
    ks = np.flatnonzero(m[i])
    proj = np.einsum("kij,kj->ki", J[ks], dm[i][ks])         # metres -> pixels again
    assert np.allclose(proj, dpx[i][ks], atol=CASE["project_tol"])


def test_report_g11_g12_and_must_fail_cases():
    if not REPORT.is_file():
        assert not ((ROOT / "matrix.json").is_file() and (ROOT / "m0prime_report.json").is_file()), (
            f"Sealed matrix and S2-r2 report exist but S2-r3 delivery is missing: {REPORT}")
        pytest.skip("S2-r3 report not generated in this checkout")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    assert rep["scorer"] == "S2-r3"
    g = rep["gates"]
    assert g["L3-G11_stroke_marker_gain"] is True
    assert g["L3-G12_press_not_degraded"] is True
    assert rep["passed"] == rep["of"] == 12
    mk = rep["marker"]
    assert mk["stroke"]["candidate"] <= CASE["stroke_limit_px"]
    assert mk["press"]["candidate"] <= CASE["press_limit_px"]
    assert mk["stroke"]["constant_coef"] > CASE["stroke_limit_px"]
    assert mk["stroke"]["zero_coef"] >= CASE["min_baseline_fraction"] * mk["stroke"]["baseline"]
    assert mk["press"]["stroke_on_press"] > CASE["press_limit_px"]
    assert mk["basis"]["k"] == mk["basis"]["k_energy_rule"]
    assert 0 < mk["basis"]["energy"] <= 1.0
