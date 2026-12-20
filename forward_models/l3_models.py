"""Layer 3 models and sabotage pieces for M0'.

* ``ZeroModel3``      reference floor: no force, no marker motion.
* ``SynthOracle3``    the generator re-run without noise on the same A and record: the noise floor.
* ``ResidualABModel`` candidate v1: the analytic baseline plus a ridge residual on Fn, with features
  from A (vector + availability), B (per-frame vector), a causal history of vn (EMAs at four time
  constants) and the time since contact onset, plus A x history cross terms so damping, recovery and
  relaxation can modulate the time shape.
* ``UnloadScaled``    sabotage: scaled normal force on releasing frames (L3-G9 must-fail).
* ``IgnoreB``         sabotage: per-material mean Fn from training, no B at all (L3-G7 must-fail).
* ``IgnoreMemoryA``   sabotage: the candidate with A's memory slots zeroed in its features (L3-G8 must-fail).

Predictions follow the output contract (``TactileOut``).
"""

from __future__ import annotations
from tre_config import param

from pathlib import Path

import numpy as np

from episode_contract import contact_b
from episode_contract.tactile_out import TactileOut

from .analytic_ab import AnalyticABBaseline

COL = {n: i for i, n in enumerate(contact_b.COLUMN_NAMES)}
FN = COL["contact_present"]
TAUS = tuple(param("model.taus"))
MEMORY_IDX = (3, 4, 5, 6, 7)          # vector indices of beta, alpha, tau_rec, f_rel, tau_rel


def _empty_out(query) -> TactileOut:
    T = len(query.t_s)
    fc = np.full((T, 3), np.nan)
    fc[np.asarray(query.b[:, FN], bool)] = 0.0
    from episode_contract.tactile_out import N_MARKERS
    M = N_MARKERS
    return TactileOut(np.asarray(query.t_s, float), np.zeros((T, 3)), fc, np.zeros((T, M, 2)),
                      np.ones((T, M), bool), np.zeros((T, M, 3)))


class ZeroModel3:
    model_id = "zero_v1"
    role = "reference"

    def fit(self, episodes):
        return None

    def predict(self, query) -> TactileOut:
        return _empty_out(query)


_ORACLE_CACHE: dict = {}


class SynthOracle3:
    """Re-runs the declared generator with no noise (needs the kinematic record named by field_ref)."""

    model_id = "synthetic_oracle_v3"
    role = "reference"

    def fit(self, episodes):
        return None

    def predict(self, query) -> TactileOut:
        from contact_field.replay import load_record
        from episode_contract.markers import marker_layout
        from synth.layer3_gen import (CLEAN, GenConfig, load_kinematics, material_view, tactile_output)

        d = query.field_ref.get("record_dir_resolved") or query.field_ref["record_dir"]
        kin = _ORACLE_CACHE.get(("kin", d))
        if kin is None:
            kin = _ORACLE_CACHE[("kin", d)] = load_kinematics(d)
        grid_key = ("grid", d)
        layout = _ORACLE_CACHE.get(grid_key)
        if layout is None:
            layout = _ORACLE_CACHE[grid_key] = marker_layout(load_record(d).grid)
        out, _, _ = tactile_output(kin, layout, material_view(query.a, CLEAN), CLEAN, np.random.default_rng(param("matrix.default_seed")))
        return out


def featurize(query, memory_off: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(X (T, D), contact (T,)) features of one query; D is fixed by the layout below."""
    T = len(query.t_s)
    a_vec, a_avail, _ = query.a.to_arrays()
    if memory_off:
        a_vec = a_vec.copy()
        a_vec[list(MEMORY_IDX)] = 0.0
    b = np.asarray(query.b, float)
    vn = b[:, COL["vn_mps"]]
    contact = b[:, FN] > 0
    hist = np.zeros((T, len(TAUS)))
    for j, tau in enumerate(TAUS):
        dt = float(np.median(np.diff(query.t_s))) if T > 1 else 0.0
        alpha = 1.0 - np.exp(-dt / tau) if tau > 0 and T > 1 else 1.0
        acc = 0.0
        for i in range(T):
            acc = acc + alpha * (vn[i] - acc)
            hist[i, j] = acc
    onset = np.full(T, np.nan)
    t0 = None
    for i in range(T):
        if contact[i] and t0 is None:
            t0 = query.t_s[i]
        if not contact[i]:
            t0 = None
        onset[i] = 0.0 if t0 is None else query.t_s[i] - t0
    onset = np.nan_to_num(onset)
    if memory_off:
        hist = np.zeros_like(hist)
    cross = np.einsum("i,tj->tij", a_vec, hist).reshape(T, -1)
    X = np.column_stack([np.tile(a_vec, (T, 1)), np.tile(a_avail, (T, 1)), b, hist, onset[:, None], cross])
    if memory_off:
        cols = [0, 1, 2] + list(MEMORY_IDX)
        keep = np.ones(X.shape[1], bool)
        keep[[c for c in cols]] = False
        X[:, ~keep] = 0.0                       # memory-only entries carry no information
    return X, contact


def _marker_px_m_jacobian(layout, h: float = param("model.jacobian_step_m")) -> np.ndarray:
    """Forward Jacobian d(uv_px)/d(p_body_m) at each marker's reference point, (M, 2, 3).

    Central differences of the camera projection; inverse (pinv) turns a pixel-space correction into
    the minimum-norm surface displacement, so ``marker_disp_px`` and ``marker_disp_surface_m`` stay
    the same convention. Rows of invalid markers are zero."""
    from contact_field.points import body_to_uv

    ref = np.asarray(layout.ref_surface_body_m, float)
    valid = np.asarray(layout.valid, bool)
    J = np.zeros((ref.shape[0], 2, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        J[:, :, j] = (body_to_uv(ref + e) - body_to_uv(ref - e)) / (2.0 * h)
    J[~valid] = 0.0
    return J


class ResidualABModel:
    """Candidate v1.

    Two branches on one feature map (``featurize``):
    * Fn: ridge on ``true - analytic`` over every contact frame of every training episode;
    * marker: frame-level PCA of the stroke contact-frame residual field ``true - analytic``
      (training materials, stroke episodes only -- press is already at the noise floor), coefficients
      predicted by the same ridge features, rank from the training residual energy. The correction is
      added back on stroke frames only and mapped to ``marker_disp_surface_m`` through the local
      camera Jacobian.
    """

    model_id = "residual_ab_v1"
    role = "candidate"
    MARKER_ENERGY = param("model.marker_energy")          # cumulative training-residual energy that fixes k

    def __init__(self, ridge: float = param("model.ridge"), memory_off: bool = False, marker_energy: float | None = None):
        self.ridge = ridge
        self.memory_off = memory_off
        self.marker_energy = self.MARKER_ENERGY if marker_energy is None else float(marker_energy)
        self.w: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        # marker branch (all None until fitted on stroke episodes)
        self.marker_mean: np.ndarray | None = None
        self.marker_basis: np.ndarray | None = None
        self.w_marker: np.ndarray | None = None
        self.marker_k: int | None = None
        self.marker_energy_used: float | None = None
        self.marker_const: np.ndarray | None = None      # train-mean coefficient vector (must-fail 2)
        self.marker_use_constant = False
        self.marker_on_any_action = False                # must-fail 3: drop the action gate
        self.base = AnalyticABBaseline()

    def _fit_marker_basis(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean field, orthonormal basis (marker components, k)) with k the smallest rank at the energy rule."""
        mean = X.mean(0)
        Xc = X - mean
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        if s.size == 0 or not np.any(s > 0):
            return mean, np.zeros((X.shape[1], 0))
        energy = np.cumsum(s ** 2) / np.sum(s ** 2)
        k = int(np.searchsorted(energy, self.marker_energy) + 1)
        k = max(1, min(k, vt.shape[0]))
        self.marker_energy_used = float(energy[k - 1])
        self.marker_k_rule = int(k)                       # the rank the rule demands, never tuned
        return mean, vt[:k].T

    def fit(self, episodes) -> None:
        Xs, ys = [], []
        mx, mc = [], []                                     # marker rows: features, PCA coefficients
        marker_rows = []
        for ep in episodes:
            q = ep.query()
            X, contact = featurize(q, self.memory_off)
            pred = self.base.predict(q)
            fn_true = ep.out.force_contact_n[:, 0]
            ok = contact & np.isfinite(fn_true) & np.isfinite(pred.force_contact_n[:, 0])
            if ok.any():
                Xs.append(X[ok])
                ys.append((fn_true - pred.force_contact_n[:, 0])[ok])
            if ep.action_type == "stroke":
                valid = np.asarray(ep.out.marker_valid, bool)
                good = contact & valid.all(1)
                if good.any():
                    r = (ep.out.marker_disp_px - pred.marker_disp_px)[good]
                    marker_rows.append(r.reshape(int(good.sum()), -1))
                    mx.append(X[good])
        if not Xs:
            self.w = None
            return
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        self.mean = X.mean(0)
        self.scale = X.std(0) + 1e-12
        Z = (X - self.mean) / self.scale
        n = Z.shape[1]
        self.w = np.linalg.solve(Z.T @ Z + self.ridge * n * np.eye(n), Z.T @ y)

        if not marker_rows:
            return                                      # no stroke episodes in training
        R = np.vstack(marker_rows)
        self.marker_mean, self.marker_basis = self._fit_marker_basis(R)
        self.marker_k = int(self.marker_basis.shape[1])
        if self.marker_k == 0:
            return
        C = (R - self.marker_mean) @ self.marker_basis
        self.marker_const = C.mean(0)
        Xm = np.vstack(mx)
        Zm = (Xm - self.mean) / self.scale
        self.w_marker = np.linalg.solve(Zm.T @ Zm + self.ridge * n * np.eye(n), Zm.T @ C)

    def _marker_correction(self, Z: np.ndarray, T: int, M: int) -> np.ndarray | None:
        """(T, M, 2) pixel correction, or None when the branch adds nothing."""
        if self.marker_basis is None or self.marker_mean is None or self.marker_k == 0:
            return None
        if self.marker_use_constant:
            if self.marker_const is None:
                return None
            coef = np.tile(self.marker_const, (T, 1))
        elif self.w_marker is not None:
            coef = Z @ self.w_marker
        else:
            return None
        return (coef @ self.marker_basis.T + self.marker_mean).reshape(T, M, 2)

    def predict(self, query) -> TactileOut:
        parts = self.base.predict_parts(query)
        out = parts["out"]
        T = len(out.t_s)
        M = out.marker_disp_px.shape[1]
        X, contact = featurize(query, self.memory_off)
        corr_fn = None
        Z = None
        if self.w is not None and self.mean is not None:
            Z = (X - self.mean) / self.scale
            corr_fn = Z @ self.w
        fc = out.force_contact_n.copy()
        fb = out.force_body_n.copy()
        if corr_fn is not None:
            ok = contact & np.isfinite(fc[:, 0])
            delta = np.where(ok, corr_fn, 0.0)
            fc[ok, 0] += delta[ok]
            n_w = parts["n_w"]
            fb[ok] += delta[ok, None] * n_w[ok]
        dpx = out.marker_disp_px.copy()
        dm = out.marker_disp_surface_m.copy()
        if (self.marker_on_any_action or query.action_type == "stroke") \
                and (Z is not None or self.marker_use_constant):
            corr_px = self._marker_correction(Z, T, M)
            if corr_px is not None:
                use = contact[:, None] & np.asarray(out.marker_valid, bool)
                if np.any(use):
                    from contact_field.replay import load_record
                    from episode_contract.markers import marker_layout

                    d = query.field_ref.get("record_dir_resolved") or query.field_ref["record_dir"]
                    Jp = np.linalg.pinv(_marker_px_m_jacobian(marker_layout(load_record(Path(d)).grid)))
                    dpx[use] += corr_px[use]
                    dm[use] += np.einsum("mij,tmj->tmi", Jp, corr_px)[use]
        return TactileOut(out.t_s, fb, fc, dpx, out.marker_valid, dm)


class UnloadScaled:
    """Sabotage for L3-G9: the analytic baseline with scaled normal force on the releasing frames."""

    model_id = "sabotage_unload_scaled"
    role = "sabotage"

    def __init__(self):
        self.base = AnalyticABBaseline()

    def fit(self, episodes):
        return None

    def predict(self, query) -> TactileOut:
        parts = self.base.predict_parts(query)
        out = parts["out"]
        rel = np.asarray(query.b[:, COL["normal_state_releasing"]], bool) & (np.asarray(query.b[:, FN], bool))
        fc = out.force_contact_n.copy()
        fb = out.force_body_n.copy()
        fc[rel, 0] *= param("validation.release_factor")
        n_w = parts["n_w"]
        fb[rel] -= (1.0 - param("validation.release_factor")) * out.force_contact_n[rel, 0][:, None] * n_w[rel]
        return TactileOut(out.t_s, fb, fc, out.marker_disp_px, out.marker_valid, out.marker_disp_surface_m)


class IgnoreB:
    """Sabotage for L3-G7: per-material mean Fn from training; no geometry, no marker field."""

    model_id = "sabotage_ignore_b"
    role = "sabotage"

    def __init__(self):
        self.mean: dict[str, float] = {}

    def fit(self, episodes) -> None:
        sums, counts = {}, {}
        for ep in episodes:
            contact = np.asarray(ep.query().b[:, FN], bool) & np.isfinite(ep.out.force_contact_n[:, 0])
            sums[ep.a.material_id] = sums.get(ep.a.material_id, 0.0) + float(np.sum(ep.out.force_contact_n[contact, 0]))
            counts[ep.a.material_id] = counts.get(ep.a.material_id, 0) + int(contact.sum())
        self.mean = {k: sums[k] / max(counts[k], 1) for k in sums}

    def predict(self, query) -> TactileOut:
        out = _empty_out(query)
        contact = np.asarray(query.b[:, FN], bool)
        out.force_contact_n[contact, 0] = self.mean.get(query.a.material_id, 0.0)
        return out


class IgnoreMemoryA(ResidualABModel):
    model_id = "sabotage_ignore_memory_a"
    role = "sabotage"

    def __init__(self, ridge: float = param("model.ridge")):
        super().__init__(ridge=ridge, memory_off=True)
