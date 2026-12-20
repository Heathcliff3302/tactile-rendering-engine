"""Classify interaction events with independent normal and tangential hysteresis."""

from __future__ import annotations

from tre_config import param

from dataclasses import dataclass, field

import numpy as np

STATE_PARAMS = param("geometry.state.state_params")

NORMAL_STATES = ("none", "approaching", "pressing", "holding", "releasing", "separated")
IS_V2_CONTACT_MODE = {"none": "no_contact", "approaching": "approach", "pressing": "loading", "holding": "hold",
                      "sliding": "sliding", "releasing": "unloading", "separated": "no_contact"}


@dataclass
class StateOutput:
    normal_state: str
    tangential_state: str | None
    state: str
    event_onset: bool
    event_release: bool
    event_impact: bool


@dataclass
class StateMachine:
    params: dict = field(default_factory=lambda: dict(STATE_PARAMS))
    normal: str = "none"
    tangential: str | None = None
    contact: bool = False
    dwell_n: int = 10 ** 9
    dwell_t: int = 10 ** 9
    min_dwell_frames: int = param("geometry.state.fallback_dwell_frames")

    def _normal_in_contact(self, vn: float) -> str:
        p, cur = self.params, self.normal
        if cur == "pressing" and vn < -p["vn_off_mps"]:
            return "pressing"
        if cur == "releasing" and vn > p["vn_off_mps"]:
            return "releasing"
        if vn < -p["vn_on_mps"]:
            return "pressing"
        if vn > p["vn_on_mps"]:
            return "releasing"
        if abs(vn) <= p["vn_off_mps"] or cur in ("holding", "pressing", "releasing"):
            return "holding"
        return cur if cur in ("pressing", "releasing", "holding") else "holding"

    def _normal_free(self, gap: float, vn: float, released_now: bool) -> str:
        p, cur = self.params, self.normal
        near = gap <= p["g_near_m"]
        if (released_now or cur == "separated") and near and vn >= -p["vn_off_mps"]:
            return "separated"
        if near and (vn < -p["vn_on_mps"] or (cur == "approaching" and vn < -p["vn_off_mps"])):
            return "approaching"
        return "none"

    def _tangential(self, vt_speed: float) -> str:
        p = self.params
        if self.tangential == "sliding":
            return "sliding" if vt_speed > p["vt_off_mps"] else "static"
        return "sliding" if vt_speed > p["vt_on_mps"] else "static"

    def update(self, contact_present: bool, gap_mesh_m: float, vn_mps: float, vt_speed_mps: float) -> StateOutput:
        p = self.params
        onset = contact_present and not self.contact
        release = self.contact and not contact_present
        impact = bool(onset and -vn_mps >= p["v_impact_mps"])
        if contact_present:
            want = "pressing" if onset else self._normal_in_contact(vn_mps)
            want_t = self._tangential(vt_speed_mps) if not onset else ("sliding" if vt_speed_mps > p["vt_on_mps"]
                                                                       else "static")
        else:
            want, want_t = self._normal_free(gap_mesh_m, vn_mps, release), None
        forced = onset or release
        if forced or want == self.normal or self.dwell_n >= self.min_dwell_frames:
            if want != self.normal:
                self.dwell_n = 0
            self.normal = want
        if forced or want_t == self.tangential or self.dwell_t >= self.min_dwell_frames or want_t is None:
            if want_t != self.tangential:
                self.dwell_t = 0
            self.tangential = want_t
        self.dwell_n += 1
        self.dwell_t += 1
        self.contact = contact_present
        if self.contact and self.tangential == "sliding":
            state = "sliding"
        else:
            state = self.normal
        return StateOutput(self.normal, self.tangential, state, onset, release, impact)


def min_dwell_frames(t_s, min_dwell_s: float | None = None) -> int:
    """Convert dwell duration to frames using the median timestamp interval."""
    t = np.asarray(t_s, float)
    if t.size < 2:
        return 1
    dt = float(np.median(np.diff(t)))
    return max(1, int(round((STATE_PARAMS["min_dwell_s"] if min_dwell_s is None else min_dwell_s) / dt)))


def _dwell(params: dict, t_s) -> int:
    if "min_dwell_frames" in params:            # explicit override (tests only; not a STATE_PARAMS key)
        return int(params["min_dwell_frames"])
    return min_dwell_frames(t_s) if t_s is not None else param("geometry.state.fallback_dwell_frames")


def classify(contact: np.ndarray, gap_mesh: np.ndarray, vn: np.ndarray, vt_speed: np.ndarray,
             params: dict | None = None, *, t_s=None) -> list[StateOutput]:
    params = dict(params or STATE_PARAMS)
    sm = StateMachine(params, min_dwell_frames=_dwell(params, t_s))
    return [sm.update(bool(c), float(g), float(v), float(s)) for c, g, v, s in zip(contact, gap_mesh, vn, vt_speed)]


def frame_signals(world_record, field_record, gel_vertices_body: np.ndarray, obj) -> dict:
    """Per-frame classifier inputs from layer 1 poses and layer 2 geometry only:
    contact (mesh gap < 0), mesh gap, vn and |vt| at the reference point (the contact
    point p_c with contact, else the predicted contact point)."""
    from .kinematics import decompose, point_velocity
    from .points import contact_point
    from .prediction import gap_mesh
    from .run import quat_to_matrix

    T = len(world_record.t_s)
    out = {k: np.zeros(T) for k in ("gap", "vn", "vt")}
    out["contact"] = np.zeros(T, bool)
    grid = field_record.grid
    P, Ng, A = grid.points_m.reshape(-1, 3), grid.normals.reshape(-1, 3), grid.areas_m2.ravel()
    bounds = np.searchsorted(field_record.frame, np.arange(T + 1))
    for i in range(T):
        R = quat_to_matrix(world_record.fingertip_quat_wxyz[i])
        t = world_record.fingertip_pos_m[i]
        gap, j = gap_mesh(gel_vertices_body, R, t, obj)
        lo, hi = bounds[i], bounds[i + 1]
        if hi > lo:
            pix = field_record.pixel[lo:hi]
            x = P[pix] @ R.T + t
            n_o = field_record.normal_obj_world[lo:hi].astype(np.float64)
            w = A[pix] * np.abs(np.einsum("ij,ij->i", Ng[pix] @ R.T, n_o))
            r = contact_point(x, w, field_record.depth_m[lo:hi].astype(np.float64), obj)
        else:
            r = R @ gel_vertices_body[j] + t
        n = obj.normal(r[None])
        vn, vt = decompose(point_velocity(r[None], t, world_record.fingertip_vel_mps[i], None, obj), n)
        out["gap"][i], out["vn"][i], out["vt"][i] = gap, vn[0], np.linalg.norm(vt[0])
        out["contact"][i] = gap < 0
    return out
