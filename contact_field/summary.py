"""Layer 2 v2 contact quantities per frame and per patch.

``summarize(world_record, field, gel_vertices_body, obj)`` turns the per-pixel field
of one run into two tables:

* frame table, one row per frame (main patch = largest footprint, or whole frame);
* patch table, one row per (frame, patch_id).

Every column has an entry in ``QUALITY`` (unit, frame, status, method, valid_when).
Missing values are NaN in arrays and empty cells in CSV; they are never 0 unless 0
is the real value (``indentation_nominal_m`` is 0 without overlap; areas are 0
without contact). Status values: ``computed`` (deterministic from poses and
geometry in simulation), ``estimated`` (approximate, or a lower bound when the
contact reaches the view edge), ``unavailable`` (not a layer 2 quantity: force,
pressure, physical area), ``measured`` (real sensors only, never written here).

Contact point p_c = depth-weighted centroid
projected onto the object; n_c = footprint-weighted mean object normal; t1/t2
from the finger lateral axis; vn < 0 approaching; curvature convex-positive.
Gel curvature is given twice: ``kappa_gel_*`` from the static map at the pixel
nearest p_c (fixed window ``CURVATURE_PARAMS["r_fit_m"]``, used for R_eq), and
``kappa_gel_patch_*`` from one fit over the whole patch (window = the patch).
"""

from __future__ import annotations

from tre_config import param

import csv
import time
from pathlib import Path

import numpy as np

from .curvature import CURVATURE_PARAMS, gel_curvature_map, gel_tensor_world, patch_curvature, relative_curvature
from .kinematics import decompose, point_velocity
from .points import (area_centroid, body_to_uv, contact_point, deepest_point, region_ellipse, tangent_basis,
                     to_full_res_uv)
from .prediction import MeshGap, predicted_contact
from .camera import camera_frame_body
from .state import IS_V2_CONTACT_MODE, STATE_PARAMS, StateMachine

V3 = ("x", "y", "z")


def _q(unit, frame, status, method, valid_when="contact"):
    return {"unit": unit, "frame": frame, "status": status, "method": method, "valid_when": valid_when}


_RESOLUTION = "x".join(map(str, param("geometry.markers.full_px")))

QUALITY = {
    "frame": _q("-", "-", "computed", "frame index", "always"),
    "t_s": _q("s", "layer 1 clock", "computed", "world.npz t_s", "always"),
    "contact_present": _q("bool", "mesh", "computed", "gap_mesh < 0 over every gel vertex", "always"),
    "contact_visible": _q("bool", "pixel", "computed", "any contact pixel", "always"),
    "view_truncated": _q("bool", "pixel", "computed", "contact reaches the view edge", "always"),
    "n_contact_px": _q("px", "pixel", "computed", "contact pixel count (pixels, not solver points)", "always"),
    "n_patches": _q("-", "pixel", "computed", "4-connected contact regions", "always"),
    "main_patch_id": _q("-", "pixel", "computed", "patch with the largest footprint"),
    "state": _q("enum", "-", "computed", "state machine from field quantities (no phase input)", "always"),
    "normal_state": _q("enum", "-", "computed", "normal sub-state", "always"),
    "tangential_state": _q("enum", "-", "computed", "tangential sub-state"),
    "contact_mode_is_v2": _q("enum", "-", "computed", "state mapped to InteractionState v2 (lossy)", "always"),
    "event_onset": _q("bool", "-", "computed", "no contact -> contact", "always"),
    "event_release": _q("bool", "-", "computed", "contact -> no contact", "always"),
    "event_impact": _q("bool", "-", "computed", "onset with -vn >= v_impact (geometry only)", "always"),
    "gap_mesh_m": _q("m", "object normal", "computed", "min phi over every gel vertex; negative = overlap", "always"),
    "indentation_nominal_m": _q("m", "object normal", "computed",
                                "max(0, -gap_mesh): nominal overlap of the undeformed gel, not physical indentation",
                                "always"),
    "max_depth_visible_m": _q("m", "object normal", "computed", "max pixel depth in view", "always"),
    "contact_point": _q("m / px", f"W, B, (u,v) {_RESOLUTION}", "computed", "depth-weighted centroid projected onto the object"),
    "deepest_point": _q("m / px", f"W, B, (u,v) {_RESOLUTION}", "computed", "deepest contact pixel (ties: lowest index)"),
    "area_centroid": _q("m / px", f"W, B, (u,v) {_RESOLUTION}", "computed", "footprint-weighted centroid of pixel points"),
    "normal_contact": _q("1", "W", "computed", "footprint-weighted mean object normal"),
    "normal_gel": _q("1", "W", "computed", "gel outward normal at the pixel nearest p_c"),
    "tilt_deg": _q("deg", "-", "computed", "angle between normal_gel and -normal_contact"),
    "t1": _q("1", "W", "computed", "finger lateral axis (body +x) projected to the contact plane"),
    "t2": _q("1", "W", "computed", "n_c x t1"),
    "vn_mps": _q("m/s", "object normal", "computed",
                 "v . n at the reference point (p_c in contact, predicted point otherwise); < 0 approaching",
                 "contact or prediction"),
    "vt": _q("m/s", "W and (t1, t2)", "computed", "kinematic relative tangential velocity, not frictional slip"),
    "vt_dir": _q("1", "(t1, t2)", "computed", "vt / |vt|", "contact and |vt| >= vt_on"),
    "approach": _q("1 / deg", "W", "computed", "direction of v at the reference point; angle to -n",
                   "|v| >= vn_on"),
    "kappa_gel": _q("1/m", "convex positive", "computed",
                    f"quadric fit, window {CURVATURE_PARAMS['r_fit_m']} m, pixel nearest p_c"),
    "kappa_gel_patch": _q("1/m", "convex positive", "computed", "quadric fit over the whole patch"),
    "kappa_obj": _q("1/m", "convex positive", "computed", "object SDF curvature at p_c"),
    "kappa_rel": _q("1/m", "contact plane", "computed", "eigenvalues of K_gel + K_obj"),
    "r_eq_m": _q("m", "-", "computed", "1 / sqrt(k' k''); null if K_rel is not positive definite"),
    "area_gel_m2": _q("m2", "-", "computed", "gel surface area inside the object", "always"),
    "footprint_m2": _q("m2", "object surface", "computed",
                       "nominal contact area = contact_area_proxy (not the physical contact area)", "always"),
    "a_eq_m": _q("m", "-", "computed", "sqrt(footprint / pi)"),
    "ellipse": _q("m / deg", "(t1, t2)", "computed", "w-weighted second moment, semi-axes 2 sqrt(lambda)"),
    "ttc_s": _q("s", "-", "computed", "gap / -vn (constant velocity); only with no contact, gap <= g_near, vn < -vn_on",
                "see method"),
    "predicted_point": _q("m / px", f"W, (u,v) {_RESOLUTION}", "computed", "gel vertex with min phi", "no contact"),
    "predicted_u": _q("px", _RESOLUTION, "computed", "full-res u of the valid pixel nearest the predicted point",
                      "no contact"),
    "predicted_v": _q("px", _RESOLUTION, "computed", "full-res v of the valid pixel nearest the predicted point",
                      "no contact"),
    "predicted_in_view": _q("bool", "-", "computed", "nearest valid pixel within k x grid spacing", "no contact"),
    "compute_ms": _q("ms", "-", "computed", "layer 2 field + quantities for this frame", "always"),
    "physical_contact_area_m2": _q("m2", "-", "unavailable", "layer 3", "never"),
    "force": _q("N", "-", "unavailable", "layer 3", "never"),
    "pressure": _q("Pa", "-", "unavailable", "layer 3", "never"),
    "penetration_m": _q("m", "-", "unavailable", "no constraint solver (one-way kinematic coupling)", "never"),
}
#: Columns whose status drops to ``estimated`` (lower bound / biased) when view_truncated.
TRUNCATION_SENSITIVE = ("area_gel_m2", "footprint_m2", "a_eq_m", "ellipse", "contact_point", "area_centroid",
                        "deepest_point", "kappa_gel_patch", "max_depth_visible_m")


def frame_columns() -> list[str]:
    cols = ["frame", "t_s", "contact_present", "contact_visible", "view_truncated", "n_contact_px", "n_patches",
            "main_patch_id", "state", "normal_state", "tangential_state", "contact_mode_is_v2",
            "event_onset", "event_release", "event_impact", "gap_mesh_m", "indentation_nominal_m",
            "max_depth_visible_m"]
    for p in ("contact_point", "deepest_point", "area_centroid"):
        cols += [f"{p}_{a}_w" for a in V3] + [f"{p}_{a}_b" for a in V3] + [f"{p}_u", f"{p}_v"]
    cols += [f"normal_contact_{a}" for a in V3] + [f"normal_gel_{a}" for a in V3] + ["tilt_deg"]
    cols += [f"t1_{a}" for a in V3] + [f"t2_{a}" for a in V3]
    cols += ["vn_mps"] + [f"vt_{a}_mps" for a in V3] + ["vt_t1_mps", "vt_t2_mps", "vt_speed_mps", "vt_dir_t1",
                                                        "vt_dir_t2"]
    cols += [f"approach_dir_{a}" for a in V3] + ["approach_angle_deg"]
    cols += ["kappa_gel_1", "kappa_gel_2", "kappa_gel_window_m", "kappa_gel_patch_1", "kappa_gel_patch_2",
             "kappa_gel_patch_window_m", "kappa_obj_1", "kappa_obj_2", "kappa_rel_1", "kappa_rel_2", "r_eq_m"]
    cols += ["area_gel_m2", "footprint_m2", "a_eq_m", "ellipse_a_m", "ellipse_b_m", "ellipse_angle_deg"]
    cols += ["ttc_s"] + [f"predicted_point_{a}_w" for a in V3] + ["predicted_u", "predicted_v", "predicted_in_view"]
    cols += ["compute_ms"]
    return cols


PATCH_EXTRA = ["patch_id", "patch_state", "patch_tangential_state", "u_min", "u_max", "v_min", "v_max"]
PATCH_SHARED = [c for c in frame_columns() if c.startswith(("contact_point", "deepest_point", "area_centroid",
                                                             "normal_", "tilt", "t1_", "t2_", "vn_", "vt_",
                                                             "kappa_", "r_eq", "area_gel", "footprint", "a_eq",
                                                             "ellipse", "n_contact_px"))]


def patch_columns() -> list[str]:
    return ["frame", "t_s"] + PATCH_EXTRA + PATCH_SHARED


STRING_COLS = {"state", "normal_state", "tangential_state", "contact_mode_is_v2", "patch_state",
               "patch_tangential_state"}
BOOL_COLS = {"contact_present", "contact_visible", "view_truncated", "event_onset", "event_release",
             "event_impact", "predicted_in_view"}


def _put3(row, prefix, v, suffix=""):
    for a, x in zip(V3, v):
        row[f"{prefix}_{a}{suffix}"] = float(x)


class _Ctx:
    def __init__(self, field, gel_vertices_body, obj):
        g = field.grid
        self.grid = g
        self.P = g.points_m.reshape(-1, 3)
        self.N = g.normals.reshape(-1, 3)
        self.A = g.areas_m2.ravel()
        self.cmap = gel_curvature_map(g)
        self.V = gel_vertices_body
        self.mesh_gap = MeshGap(self.V, obj)
        self.camera_frame = camera_frame_body()
        self.obj = obj
        from .acceptance_quantities import grid_spacing_m

        self.spacing = grid_spacing_m(g)


def _point_cols(row, prefix, p_w, R, t, ctx):
    p_b = (p_w - t) @ R
    _put3(row, prefix, p_w, "_w")
    _put3(row, prefix, p_b, "_b")
    u, v = body_to_uv(p_b, frame=ctx.camera_frame)
    row[f"{prefix}_u"], row[f"{prefix}_v"] = float(u), float(v)


def _region_quantities(row, pix, depth, n_o, R, t, v_body, ctx):
    """Fill the patch-level columns for one set of contact pixels; returns p_c (world)."""
    obj = ctx.obj
    Pb, Nb, Ap = ctx.P[pix], ctx.N[pix], ctx.A[pix]
    x = Pb @ R.T + t
    n_g = Nb @ R.T
    w = Ap * np.abs(np.einsum("ij,ij->i", n_g, n_o))
    p_c = contact_point(x, w, depth, obj)
    _point_cols(row, "contact_point", p_c, R, t, ctx)
    _point_cols(row, "deepest_point", deepest_point(x, depth, pix)[0], R, t, ctx)
    _point_cols(row, "area_centroid", area_centroid(x, w), R, t, ctx)
    n_c = w @ n_o
    n_c /= np.linalg.norm(n_c)
    dx = x - p_c
    j = int(np.argmin(np.einsum("ij,ij->i", dx, dx)))
    _put3(row, "normal_contact", n_c)
    _put3(row, "normal_gel", n_g[j])
    row["tilt_deg"] = float(np.degrees(np.arccos(np.clip(-n_g[j] @ n_c, -1, 1))))
    t1, t2 = tangent_basis(n_c, R)
    _put3(row, "t1", t1)
    _put3(row, "t2", t2)
    vel = point_velocity(p_c[None], t, v_body, None, obj)
    vn, vt = decompose(vel, n_c[None])
    vt = vt[0]
    row["vn_mps"] = float(vn[0])
    _put3(row, "vt", vt, "_mps")
    row["vt_t1_mps"], row["vt_t2_mps"] = float(vt @ t1), float(vt @ t2)
    speed = float(np.linalg.norm(vt))
    row["vt_speed_mps"] = speed
    if speed >= STATE_PARAMS["vt_on_mps"]:
        row["vt_dir_t1"], row["vt_dir_t2"] = float(vt @ t1 / speed), float(vt @ t2 / speed)
    # curvature
    k_map = ctx.cmap["kappa"].reshape(-1, 2)[pix[j]]
    row["kappa_gel_1"], row["kappa_gel_2"] = float(k_map[0]), float(k_map[1])
    row["kappa_gel_window_m"] = float(ctx.cmap["r_fit_m"])
    fit = patch_curvature(Pb, Nb, Pb[j])
    if fit is not None:
        row["kappa_gel_patch_1"], row["kappa_gel_patch_2"] = float(fit.k[0]), float(fit.k[1])
        row["kappa_gel_patch_window_m"] = fit.window_m
    k_obj, _ = obj.curvature(p_c[None])
    row["kappa_obj_1"], row["kappa_obj_2"] = float(k_obj[0, 0]), float(k_obj[0, 1])
    gel_T = gel_tensor_world(ctx.cmap, pix[j], Nb[j], R)
    if gel_T is not None:
        obj_T = obj.curvature_tensor(p_c) if hasattr(obj, "curvature_tensor") else np.zeros((3, 3))
        rel = relative_curvature(gel_T, obj_T, t1, t2)
        row["kappa_rel_1"], row["kappa_rel_2"] = float(rel.k_rel[0]), float(rel.k_rel[1])
        if rel.r_eq_m is not None:
            row["r_eq_m"] = rel.r_eq_m
    # area and shape
    row["area_gel_m2"] = float(Ap.sum())
    row["footprint_m2"] = float(w.sum())
    e = region_ellipse(x, w, obj, t1, t2, projected=x + depth[:, None] * n_o)
    row["a_eq_m"], row["ellipse_a_m"], row["ellipse_b_m"], row["ellipse_angle_deg"] = e.a_eq_m, e.a_m, e.b_m, \
        e.angle_deg
    row["n_contact_px"] = int(pix.size)
    return p_c, vel[0], n_c


def summarize(world_record, field, gel_vertices_body: np.ndarray, obj) -> dict:
    """Returns {"frames": dict of column -> array (T,), "patches": dict of column -> array (P,)}."""
    from .run import quat_to_matrix

    ctx = _Ctx(field, gel_vertices_body, obj)
    T = len(world_record.t_s)
    fcols, pcols = frame_columns(), patch_columns()
    frames = {c: (np.empty(T, object) if c in STRING_COLS else np.full(T, np.nan)) for c in fcols}
    patches = []
    from .state import min_dwell_frames

    dwell = min_dwell_frames(world_record.t_s)
    machine = StateMachine(min_dwell_frames=dwell)
    patch_machines: dict[int, StateMachine] = {}
    bounds = np.searchsorted(field.frame, np.arange(T + 1))
    for i in range(T):
        start = time.perf_counter()
        R = quat_to_matrix(world_record.fingertip_quat_wxyz[i])
        t = world_record.fingertip_pos_m[i]
        v_body = world_record.fingertip_vel_mps[i]
        row = {c: (None if c in STRING_COLS else np.nan) for c in fcols}
        row["frame"], row["t_s"] = i, float(world_record.t_s[i])
        lo, hi = bounds[i], bounds[i + 1]
        pix_all = field.pixel[lo:hi]
        # the predicted point (a search over every valid pixel) is needed only without contact pixels
        pred = predicted_contact(ctx.V, ctx.grid, R, t, v_body, None, obj, ctx.spacing,
                                 mesh_gap=ctx.mesh_gap) if hi == lo else None
        gap = pred.gap_m if pred is not None else ctx.mesh_gap(R, t)[0]
        row["gap_mesh_m"] = gap
        row["indentation_nominal_m"] = max(0.0, -gap)
        row["contact_present"] = gap < 0
        row["contact_visible"] = hi > lo
        row["view_truncated"] = bool(field.touches_view_edge[i])
        row["n_contact_px"] = int(hi - lo)
        row["max_depth_visible_m"] = float(field.max_depth_m[i])
        row["area_gel_m2"] = float(field.area_m2[i])
        row["footprint_m2"] = float(field.footprint_m2[i])
        ids = field.patch_id[lo:hi]
        uniq = np.unique(ids)
        row["n_patches"] = int(uniq.size)
        main = None
        if hi > lo:
            best = -1.0
            for pid in uniq:
                sel = ids == pid
                pix = pix_all[sel]
                prow = {c: (None if c in STRING_COLS else np.nan) for c in pcols}
                prow["frame"], prow["t_s"], prow["patch_id"] = i, float(world_record.t_s[i]), int(pid)
                n_o = field.normal_obj_world[lo:hi][sel].astype(np.float64)
                p_c, v_rc, _ = _region_quantities(prow, pix, field.depth_m[lo:hi][sel].astype(np.float64), n_o,
                                                  R, t, v_body, ctx)
                uv = to_full_res_uv(ctx.grid, pix)
                prow["u_min"], prow["u_max"] = float(uv[:, 0].min()), float(uv[:, 0].max())
                prow["v_min"], prow["v_max"] = float(uv[:, 1].min()), float(uv[:, 1].max())
                sm = patch_machines.setdefault(int(pid), StateMachine(min_dwell_frames=dwell))
                out = sm.update(True, -float(field.depth_m[lo:hi][sel].max()), prow["vn_mps"], prow["vt_speed_mps"])
                prow["patch_state"], prow["patch_tangential_state"] = out.state, out.tangential_state
                patches.append(prow)
                if prow["footprint_m2"] > best:
                    best, main = prow["footprint_m2"], (prow, p_c, v_rc)
            for pid in list(patch_machines):
                if pid not in uniq:
                    del patch_machines[pid]
        if main is not None:
            prow, p_c, v_r = main
            row["main_patch_id"] = prow["patch_id"]
            for c in PATCH_SHARED:
                if c not in ("n_contact_px",):
                    row[c] = prow[c]
            row["footprint_m2"] = float(field.footprint_m2[i])
            row["area_gel_m2"] = float(field.area_m2[i])
            n_r = np.array([row["normal_contact_x"], row["normal_contact_y"], row["normal_contact_z"]])
            vn_r = row["vn_mps"]
            vt_speed = row["vt_speed_mps"]
        else:
            row["vn_mps"] = pred.vn_mps
            n_r = obj.normal(pred.point_world_m[None])[0]
            v_r = point_velocity(pred.point_world_m[None], t, v_body, None, obj)[0]
            vn_r, vt_speed = pred.vn_mps, 0.0
            _put3(row, "predicted_point", pred.point_world_m, "_w")
            row["predicted_u"], row["predicted_v"] = (float(pred.uv_full[0]), float(pred.uv_full[1]))
            row["predicted_in_view"] = pred.in_view
            if pred.ttc_s is not None:
                row["ttc_s"] = pred.ttc_s
        speed = float(np.linalg.norm(v_r))
        if speed >= STATE_PARAMS["vn_on_mps"]:
            _put3(row, "approach_dir", v_r / speed)
            row["approach_angle_deg"] = float(np.degrees(np.arccos(np.clip(-(v_r @ n_r) / speed, -1, 1))))
        out = machine.update(bool(row["contact_present"]), gap, float(vn_r), float(vt_speed))
        row["state"], row["normal_state"], row["tangential_state"] = out.state, out.normal_state, out.tangential_state
        row["contact_mode_is_v2"] = IS_V2_CONTACT_MODE[out.state]
        row["event_onset"], row["event_release"], row["event_impact"] = out.event_onset, out.event_release, \
            out.event_impact
        row["compute_ms"] = float(field.compute_ms[i]) + (time.perf_counter() - start) * 1e3
        for c in fcols:
            frames[c][i] = row[c]
    ptab = {c: (np.array([p[c] for p in patches], dtype=object) if c in STRING_COLS
                else np.array([np.nan if p[c] is None else p[c] for p in patches], dtype=float)) for c in pcols}
    for c in BOOL_COLS & set(fcols):
        frames[c] = frames[c].astype(bool)
    return {"frames": frames, "patches": ptab}


def _cell(c, v):
    if c in STRING_COLS:
        return "" if v is None else str(v)
    if c in BOOL_COLS:
        return "true" if bool(v) else "false"
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return ""
    if c in ("frame", "n_contact_px", "n_patches", "main_patch_id", "patch_id"):
        return str(int(v))
    return repr(float(v))


def write_tables(directory: Path, tables: dict) -> None:
    for name, key, cols in (("contact_frames.csv", "frames", frame_columns()),
                            ("contact_patches.csv", "patches", patch_columns())):
        tab = tables[key]
        n = len(tab[cols[0]])
        with open(Path(directory) / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for r in range(n):
                w.writerow([_cell(c, tab[c][r]) for c in cols])


# ---------------------------------------------------------------- storage (npz f_* / p_*) and load-time checks

def table_arrays(tables: dict) -> dict:
    """npz arrays for both tables: strings as unicode ('' = null), bools as bool, rest float64."""
    out = {}
    for prefix, key in (("f_", "frames"), ("p_", "patches")):
        for c, v in tables[key].items():
            if c in STRING_COLS:
                out[prefix + c] = np.array(["" if x is None else str(x) for x in v], dtype=str)
            elif c in BOOL_COLS:
                out[prefix + c] = np.asarray(v, dtype=bool)
            else:
                out[prefix + c] = np.asarray(v, dtype=np.float64)
    return out


def read_tables(arrays) -> dict | None:
    """Inverse of ``table_arrays`` ('' -> None); None if the record has no tables."""
    if "f_frame" not in arrays:
        return None
    tables = {}
    for prefix, key, cols in (("f_", "frames", frame_columns()), ("p_", "patches", patch_columns())):
        missing = [c for c in cols if prefix + c not in arrays]
        if missing:
            raise ValueError(f"record table {key} lacks columns {missing[:5]}")
        tab = {}
        for c in cols:
            a = arrays[prefix + c]
            tab[c] = np.array([None if x == "" else str(x) for x in a], dtype=object) if c in STRING_COLS else a
        tables[key] = tab
    return tables


def record_metadata() -> dict:
    from .curvature import CURVATURE_ALGO

    return {
        "quality": QUALITY,
        "quality_rules": {
            "status_values": ["computed", "estimated", "unavailable", "measured"],
            "measured": "real sensors only; never written by layer 2",
            "view_truncated": f"when true, {list(TRUNCATION_SENSITIVE)} are estimated (lower bound / biased); "
                              "mesh-level quantities (gap_mesh, indentation_nominal, predicted point) are not affected",
            "null": "NaN in npz, empty cell in CSV; never replaced by 0",
        },
        "state_params": STATE_PARAMS,
        "curvature_params": {**CURVATURE_PARAMS, "algo": CURVATURE_ALGO},
        "renamed_from_v1": {"slip_mps": "vt_world_mps", "normal_world": "normal_obj_world"},
        "vt_definition": "kinematic relative tangential velocity of the undeformed gel point; not frictional slip "
                         "(that is layer 3)",
        "tables": {"frames": "contact_frames.csv / f_*", "patches": "contact_patches.csv / p_*",
                   "main_patch": "largest footprint"},
    }


_CONTACT_ONLY = ("contact_point_x_w", "normal_contact_x", "t1_x", "kappa_gel_1", "kappa_obj_1", "a_eq_m")


def _read_csv(path: Path, cols: list[str]) -> dict:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if rows[0] != cols:
        raise ValueError(f"{path.name}: header does not match the v2 columns")
    return {c: [r[k] for r in rows[1:]] for k, c in enumerate(cols)}


def validate_tables(tables: dict, directory: Path | None = None) -> None:
    """G32 load-time checks. Raises ValueError on:
    a no-contact row with a contact point / normal / curvature; a contact row without a
    contact point; a CSV that differs from the npz tables; a tangent basis that is not
    orthonormal or not perpendicular to n_c."""
    for key, contact_col in (("frames", "contact_visible"), ("patches", None)):
        tab = tables[key]
        n = len(tab["frame"])
        if n == 0:
            continue
        contact = np.asarray(tab[contact_col], bool) if contact_col else np.ones(n, bool)
        for c in _CONTACT_ONLY:
            v = np.asarray(tab[c], float)
            if np.any(np.isfinite(v[~contact])):
                raise ValueError(f"{key}: a no-contact row has a value in {c}")
        if np.any(~np.isfinite(np.asarray(tab["contact_point_x_w"], float)[contact])):
            raise ValueError(f"{key}: a contact row lacks the contact point")
        if contact.any():
            t1 = np.column_stack([np.asarray(tab[f"t1_{a}"], float)[contact] for a in V3])
            t2 = np.column_stack([np.asarray(tab[f"t2_{a}"], float)[contact] for a in V3])
            nc = np.column_stack([np.asarray(tab[f"normal_contact_{a}"], float)[contact] for a in V3])
            B = np.stack([t1, t2, nc], axis=1)
            err = np.abs(np.einsum("kij,klj->kil", B, B) - np.eye(3)).max()
            from .acceptance_quantities import THRESHOLDS_Q

            if err > THRESHOLDS_Q["g32_tangent_basis_tol"]:
                raise ValueError(f"{key}: tangent basis not orthonormal / not perpendicular to n_c ({err:.2e})")
    if directory is None:
        return
    for name, key, cols in (("contact_frames.csv", "frames", frame_columns()),
                            ("contact_patches.csv", "patches", patch_columns())):
        path = Path(directory) / name
        if not path.exists():
            raise ValueError(f"{name} is missing next to the record")
        got = _read_csv(path, cols)
        tab = tables[key]
        for c in cols:
            expect = [_cell(c, v) for v in tab[c]]
            if got[c] != expect:
                row = next(i for i, (a, b) in enumerate(zip(got[c], expect)) if a != b) if len(got[c]) == len(expect) \
                    else "length"
                raise ValueError(f"{name}: column {c} differs from the npz table (row {row})")
