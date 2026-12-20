"""Layer 3 metrics on the standard tactile v1.

Per episode, against a prediction (``TactileOut``):

* Fn RMSE on contact frames, split by contract B's state columns (pressing / holding / releasing /
  sliding) and pooled (``fn_all``); NaN frames are excluded, zero-force-in-contact frames count;
* the unloading hysteresis error: on releasing frames, the mean |Fn - Fn_at_same_indentation_on_loading|
  against the episode's own loading branch (a property of the data, used by L3-G9);
* marker RMSE (px) on valid markers, and on valid contact-frame markers.

``segment_errors`` returns per-frame arrays for the ratio assertions of G7/G8.
"""

from __future__ import annotations

import numpy as np

from episode_contract import contact_b

COL = {n: i for i, n in enumerate(contact_b.COLUMN_NAMES)}


def contact_mask(ep) -> np.ndarray:
    return np.asarray(ep.b[:, COL["contact_present"]], bool)


def state_mask(ep, name: str) -> np.ndarray:
    contact = contact_mask(ep)
    if name == "sliding":
        return contact & np.asarray(ep.b[:, COL["tangential_sliding"]], bool)
    return contact & np.asarray(ep.b[:, COL[f"normal_state_{name}"]], bool)


def fn_error(ep, pred) -> np.ndarray:
    """(T,) signed Fn error on contact frames, NaN elsewhere."""
    true = ep.out.force_contact_n[:, 0]
    got = pred.force_contact_n[:, 0]
    err = np.where(contact_mask(ep) & np.isfinite(true) & np.isfinite(got), got - true, np.nan)
    return err


def rms(values) -> float | None:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if v.size else None


def unload_hysteresis(ep) -> float | None:
    """Mean |Fn(releasing) - Fn(loading at the same nominal indentation)| of the ground truth."""
    delta = np.asarray(ep.b[:, COL["indentation_nominal_m"]], float)
    fn = ep.out.force_contact_n[:, 0]
    load = state_mask(ep, "pressing") | state_mask(ep, "holding")
    unload = state_mask(ep, "releasing")
    if not load.any() or not unload.any():
        return None
    d_load, f_load = delta[load], fn[load]
    out = []
    for d, f in zip(delta[unload], fn[unload]):
        j = int(np.argmin(np.abs(d_load - d)))
        out.append(abs(f - f_load[j]))
    return float(np.mean(out))


def evaluate(ep, pred) -> dict:
    err = fn_error(ep, pred)
    out = {}
    for name in ("pressing", "holding", "releasing", "sliding"):
        m = state_mask(ep, name)
        out[f"fn_{name}_rmse_n"] = rms(err[m])
        out[f"fn_{name}_frames"] = int(m.sum())
    out["fn_all_rmse_n"] = rms(err)
    valid = ep.out.marker_valid
    dpx = (pred.marker_disp_px - ep.out.marker_disp_px)[valid]
    out["marker_rmse_px"] = float(np.sqrt(np.mean(dpx ** 2))) if dpx.size else None
    contact = contact_mask(ep)[:, None] & valid
    dpxc = (pred.marker_disp_px - ep.out.marker_disp_px)[contact]
    out["marker_contact_rmse_px"] = float(np.sqrt(np.mean(dpxc ** 2))) if dpxc.size else None
    out["unload_hysteresis_n"] = unload_hysteresis(ep)
    return out


def pooled(episodes, preds) -> dict:
    """Pool the per-frame squared Fn errors of all episodes (one number per segment)."""
    acc: dict[str, list] = {}
    for ep, pred in zip(episodes, preds):
        err = fn_error(ep, pred)
        for name in ("pressing", "holding", "releasing", "sliding"):
            m = state_mask(ep, name)
            acc.setdefault(f"fn_{name}", []).append(err[m])
        acc.setdefault("fn_all", []).append(err[~np.isnan(err)])
    return {f"{k}_rmse_n": rms(np.concatenate(v)) for k, v in acc.items()}


def dataset_fingerprint(root) -> dict:
    """Hash the matrix contents, not just the directory names."""
    from .provenance import inspect
    from pathlib import Path
    return inspect(Path(root))
