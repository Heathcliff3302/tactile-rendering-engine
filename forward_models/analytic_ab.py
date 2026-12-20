"""Analytic A+B baseline.

Predicts the standard tactile v1 from contract A (stiffness, friction), contract B (per-frame
contact geometry) and the layer 2 record handle, with **no** viscoelasticity, recovery or
relaxation (those are left to the residual model, so the baseline and the zero model do not tie):

* indentation split between finger and object: finger ``F_f(d_f)`` (finger x probe static
  stiffness), object Hertz with A's compliance; bisection, rigid -> ``d_o = 0``;
* ``Fn = F_f(d_f)``;
* ``Ft`` = kinetic Coulomb ``-mu_k Fn`` along the stroke direction on B's sliding frames, 0 otherwise;
* marker field: the same declared quasi-static Hertz radial/bulge field as the generator, amplitude
  ``d_f`` (no rate term, no relaxation), shear from ``Ft``.

The model reads the layer 2 record named by ``field_ref`` (geometry only). Every layer-2-derived
input goes through ``QueryV2`` or that handle, so the B-shuffle ablation of L3-G7 also moves the
handle and cannot be bypassed.
"""

from __future__ import annotations
from tre_config import param

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from contact_field.replay import load_record
from episode_contract.tactile_out import TactileOut

from synth.layer3_gen import (GenConfig, Kinematics, a_contact, finger_force, marker_fields, material_view,
                              split_indentation, _quat_matrix)


@dataclass
class AnalyticABBaseline:
    model_id: str = "analytic_ab_v1"
    role: str = "baseline"
    cfg: GenConfig = field(default_factory=lambda: GenConfig(noise=False))

    def fit(self, episodes) -> None:
        return None                                   # nothing to fit

    def _record(self, query):
        d = query.field_ref.get("record_dir_resolved") or query.field_ref.get("record_dir")
        if not d:
            raise ValueError("query has no layer 2 record handle (field_ref.record_dir)")
        rec = load_record(Path(d))
        frames = _fit_frames(rec.tables["frames"], len(query.t_s))
        return frames, rec.grid, rec.metadata

    def predict(self, query) -> TactileOut:
        return self.predict_parts(query)["out"]

    def predict_parts(self, query) -> dict:
        """The prediction plus the contact-frame basis it was built in (n, t1, t2), for models that
        adjust Fn and must rebuild the body-frame force consistently."""
        from contact_field.acceptance_quantities import grid_spacing_m
        from episode_contract.markers import marker_layout
        from synth.layer3_gen import coulomb_limit_mask

        frames, grid, meta = self._record(query)
        t = np.asarray(query.t_s, float)
        delta = np.asarray(query.b[:, _col("indentation_nominal_m")], float)
        # A positive vertex overlap may be too small to cover a pixel. The
        # contact basis only exists where the field is visible, as in the generator.
        contact = (np.asarray(query.b[:, _col("contact_present")], bool) & (delta > 0)
                   & np.asarray(frames["contact_visible"], bool))
        r_eq_col = query.b[:, _col("r_eq_m")]
        r_eq = float(np.median(r_eq_col[np.isfinite(r_eq_col)])) if np.isfinite(r_eq_col).any() else param("model.fallback_radius_m")
        mat = material_view(query.a, self.cfg)
        d_f, _ = split_indentation(delta, mat, r_eq)
        fn = np.where(contact, finger_force(d_f), 0.0)
        stroke_dir = meta.get("stroke_direction_world")
        dir_w = np.asarray(stroke_dir, float) if stroke_dir is not None else None
        sliding = np.asarray(query.b[:, _col("tangential_sliding")], bool)
        ft = -mat.mu_k * fn * sliding.astype(float)
        kin = Kinematics(query.episode_id, query.action_type, np.empty(0), np.empty(0), np.empty(0),
                         np.empty(0), np.empty(0), t, delta, np.zeros_like(t), np.zeros_like(t), np.zeros_like(t),
                         r_eq, frames, None, np.asarray(query.pose_body, float), dir_w, {})
        layout = marker_layout(grid)
        disp_px, disp_m = marker_fields(kin, layout, ft, d_f, a_contact(delta, r_eq))
        n_w = np.column_stack([np.asarray(frames[f"normal_contact_{a}"], float) for a in "xyz"])
        t1 = np.column_stack([np.asarray(frames[f"t1_{a}"], float) for a in "xyz"])
        t2 = np.column_stack([np.asarray(frames[f"t2_{a}"], float) for a in "xyz"])
        f_world = np.zeros((len(t), 3))
        f_world[contact] = fn[contact, None] * n_w[contact]
        if dir_w is not None:
            f_world[contact] += ft[contact, None] * dir_w[None, :]
        fc = np.full((len(t), 3), np.nan)
        fc[contact, 0] = np.einsum("ij,ij->i", f_world[contact], n_w[contact])
        fc[contact, 1] = np.einsum("ij,ij->i", f_world[contact], t1[contact])
        fc[contact, 2] = np.einsum("ij,ij->i", f_world[contact], t2[contact])
        fb = np.zeros((len(t), 3))
        for i in np.flatnonzero(contact):
            f_w = fc[i, 0] * n_w[i] + fc[i, 1] * t1[i] + fc[i, 2] * t2[i]
            fb[i] = _quat_matrix(query.pose_body[i, 3:]).T @ f_w
        out = TactileOut(t.copy(), fb, fc, disp_px, np.tile(layout.valid, (len(t), 1)), disp_m)
        return {"out": out, "n_w": n_w, "t1": t1, "t2": t2, "d_f": d_f, "a": a_contact(delta, r_eq),
                "contact": contact}


def _col(name: str) -> int:
    from episode_contract import contact_b

    return contact_b.COLUMN_NAMES.index(name)


def _fit_frames(frames: dict, T: int) -> dict:
    """The record's frame table on the query's length: truncate, or pad with no-contact rows (the
    B-shuffle ablation pairs a query with another episode's record, whose length differs)."""
    n = len(frames["frame"])
    if n == T:
        return frames
    out = {}
    for k, v in frames.items():
        import numpy as np
        arr = np.asarray(v)
        if n >= T:
            out[k] = arr[:T]
            continue
        pad_shape = (T - n,) + arr.shape[1:]
        if arr.dtype.kind == "f":
            pad = np.full(pad_shape, np.nan)
            if k in ("n_contact_px", "n_patches", "max_depth_visible_m", "area_gel_m2", "footprint_m2",
                     "indentation_nominal_m", "gap_mesh_m", "vn_mps"):
                pad = np.zeros(pad_shape)
        elif arr.dtype.kind == "b":
            pad = np.zeros(pad_shape, bool)
        elif arr.dtype.kind in "iu":
            pad = np.zeros(pad_shape, arr.dtype)
        else:                                    # strings (state columns)
            pad = np.full(pad_shape, "", dtype=arr.dtype)
            if k == "normal_state":
                pad = np.full(pad_shape, "none", dtype=arr.dtype)
            elif k == "state":
                pad = np.full(pad_shape, "none", dtype=arr.dtype)
        out[k] = np.concatenate([arr, pad])
    return out


def analytic_fn(query) -> np.ndarray:
    """Fn of the analytic baseline from contract B and A alone (no record, no marker field)."""
    from synth.layer3_gen import finger_force, material_view, split_indentation

    delta = np.asarray(query.b[:, _col("indentation_nominal_m")], float)
    contact = np.asarray(query.b[:, _col("contact_present")], bool) & (delta > 0)
    r = query.b[:, _col("r_eq_m")]
    r_eq = float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else param("model.fallback_radius_m")
    d_f, _ = split_indentation(delta, material_view(query.a), r_eq)
    return np.where(contact, finger_force(d_f), 0.0)
