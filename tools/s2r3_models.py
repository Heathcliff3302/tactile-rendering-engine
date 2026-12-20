"""S2-r3. Query-only stroke regressors, plus a separate G9 instrument check."""
from tre_config import param
from contextlib import contextmanager
from copy import copy
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from contact_field import points
from episode_contract.markers import marker_layout
from forward_models.analytic_ab import analytic_fn
from forward_models.l3_models import COL, _marker_px_m_jacobian
from synth.layer3_gen import GEL_E_PA, GEL_NU, material_view
from tools.s2_models import AnalyticR2, ResidualR2, consistent_body


@contextmanager
def fixed_optics():
    """Single-process scoring of one sealed profile. Reuse only its fixed extrinsics."""
    original = points.camera_frame_body
    frame = original()
    try:
        points.camera_frame_body = lambda variant=None: frame if variant is None else original(variant)
        yield
    finally:
        points.camera_frame_body = original
        if not all(np.array_equal(x, y) for x, y in zip(original(), frame)):
            raise ValueError("camera changed during evaluation")


def release_mask(q, pred):
    return (q.b[:, COL["normal_state_releasing"]].astype(bool)
            & q.b[:, COL["contact_present"]].astype(bool) & np.isfinite(pred.fn))


def inject_release(q, clean, frames):
    """Intervene only on observable Fn of a clean prediction. No episode or target input."""
    keep = release_mask(q, clean)
    fc = clean.force_contact_n.copy()
    fc[keep, 0] *= param("validation.release_factor")
    updated = consistent_body(q, replace(clean, force_contact_n=fc), frames)
    fb = clean.force_body_n.copy()
    fb[keep] = updated.force_body_n[keep]
    return replace(updated, force_body_n=fb)


FEATURES = ("direction", "friction", "shear")


def stretch_history(t, speed, contact):
    """Travel since contact for a one-direction stroke, reset at separation."""
    travel = np.zeros(len(t))
    for i in range(1, len(t)):
        if contact[i] and contact[i - 1]:
            travel[i] = travel[i - 1] + speed[i] * (t[i] - t[i - 1])
    return travel


def designs(q, base):
    """Regress PCA coefficients on signed camera-plane loading. Only A, B, pose and L2."""
    contact = q.b[:, COL["contact_present"]].astype(bool)
    moving = q.b[:, COL["tangential_sliding"]].astype(bool) & contact
    d = np.zeros((len(contact), 2))
    if q.action_type == "stroke":
        direction = base._record(q)[2]["stroke_direction_world"]
        rotation = Rotation.from_quat(q.pose_body[:, 3:], scalar_first=True)
        d = rotation.inv().apply(direction) @ points.camera_frame_body()[1][:, :2]
    travel = stretch_history(q.t_s, q.b[:, COL["vt_speed_mps"]], contact)
    after = (travel > 0) & ~moving
    mat = material_view(q.a)
    load = analytic_fn(q) * mat.mu_k
    # Estimate an elastic trial traction (N) at camera rate. Exclude any inner
    # simulator state, oracle forces, future displacements or material identity.
    radius = np.sqrt(np.maximum(0, q.b[:, COL["r_eq_m"]] * q.b[:, COL["indentation_nominal_m"]]))
    compliance = 2 * (2 - GEL_NU) * (1 + GEL_NU) / GEL_E_PA + mat.cs_o
    trial = 8 * radius * travel / compliance
    capped = np.minimum(trial, load)
    return {
        "direction": np.hstack([d * moving[:, None], d * after[:, None]]),
        "friction": np.hstack([d * (load * flag)[:, None] for flag in (moving, after)]),
        "shear": np.hstack([d * (load * moving)[:, None], d * capped[:, None]]),
    }


def stroke_rows(ep, base):
    q = ep.query()
    keep = q.b[:, COL["contact_present"]].astype(bool) & ep.out.marker_valid.all(1)
    residual = ep.out.marker_disp_px[keep] - base.predict(q).marker_disp_px[keep]
    return ({k: x[keep] for k, x in designs(q, base).items()}, residual.reshape(len(residual), -1))


def regression(x, c, ridge):
    mean, scale = x.mean(0), x.std(0) + 1e-12
    z = (x - mean) / scale
    n = z.shape[1]
    return mean, scale, np.linalg.solve(z.T @ z + ridge * n * np.eye(n), z.T @ c)


class ResidualR3(ResidualR2):
    """Keep the R2 Fn branch, marker PCA and action gate. Refit coefficient weights only."""
    model_id = "residual_ab_r3"

    def __init__(self, feature):
        if feature not in FEATURES:
            raise ValueError("unknown feature")
        super().__init__()
        self.feature = feature

    def fit(self, episodes):
        episodes = list(episodes)
        super().fit(episodes)
        if not self.marker_k:
            return
        rows = [stroke_rows(e, self.base) for e in episodes if e.action_type == "stroke"]
        x = np.vstack([a[self.feature] for a, _ in rows])
        c = (np.vstack([r for _, r in rows]) - self.marker_mean) @ self.marker_basis
        self.x_mean, self.x_scale, self.w_marker = regression(x, c, self.ridge)

    def predict(self, query):
        branch_off = copy(self)
        branch_off.w_marker = None
        branch_off.marker_use_constant = False
        out = ResidualR2.predict(branch_off, query)
        if not self.marker_k or (query.action_type != "stroke" and not self.marker_on_any_action):
            return out
        x = designs(query, self.base)[self.feature]
        z = (x - self.x_mean) / self.x_scale
        correction = self._marker_correction(z, *out.marker_disp_px.shape[:2])
        if correction is None:
            return out
        use = query.b[:, COL["contact_present"]].astype(bool)[:, None] & out.marker_valid
        grid = self.base._record(query)[1]
        jac_inv = np.linalg.pinv(_marker_px_m_jacobian(marker_layout(grid)))
        out.marker_disp_px[use] += correction[use]
        out.marker_disp_surface_m[use] += np.einsum("mij,tmj->tmi", jac_inv, correction)[use]
        return out
