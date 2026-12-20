"""Generate a synthetic response on each contact trajectory.

Interpolate the prescribed motion on an integration clock and partition the
displacement between the two bodies. Evolve the rate and relaxation states,
limit the tangential response by the friction load, then project the marker
motion and sample forces on the observation clock. The effective radius is
summarized over the contact interval. This path is intended for offline replay.
"""

from __future__ import annotations
from tre_config import param

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from episode_contract import finger_probe as FP
from world.variant import active_variant

MODEL_ID = "synthetic_layer3_ab_v1"
DT_INNER = param("response.dt_inner")
SIGMA_F_N = param("response.sigma_f_n")
SIGMA_PX = param("response.sigma_px")
GEL_E_PA = param("response.gel_e_pa")
GEL_NU = param("response.gel_nu")
GEL_THICKNESS_M = active_variant().gel_thickness_m    # along the optical axis; fingertip variant
OUT_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "layer3"


@dataclass(frozen=True)
class GenConfig:
    sigma_f_n: float = SIGMA_F_N
    sigma_px: float = SIGMA_PX
    ignore_slot: str | None = None
    collinear_tau: bool = False
    noise: bool = True


CLEAN = GenConfig(noise=False)


# ---------------------------------------------------------------- material view

@dataclass
class Mat:
    rigid: bool
    c_o: float            # Hertz compliance (1/Pa), 0 if rigid
    cs_o: float           # Mindlin tangential compliance (1/Pa), 0 if rigid
    beta: float
    alpha: float
    tau_rec: float
    f_rel: float
    tau_rel: float
    mu_s: float
    mu_k: float
    v_s: float | None


def material_view(a, cfg: GenConfig = GenConfig()) -> Mat:
    g = a.get
    rigid = bool(g("rigid"))
    nu = g("poisson_ratio")
    c = 0.0 if rigid else float(g("compliance_pa_inv"))
    if rigid:
        cs = 0.0
    else:
        E = (1 - nu ** 2) / c
        cs = (2 - nu) / (E / (2 * (1 + nu)))
    m = Mat(rigid, c, cs, float(g("damping_gain") or 0.0), float(g("damping_rate_exponent") or 0.0),
            float(g("recovery_time_s") or param("response.inactive_time_s")), float(g("relaxation_fraction") or 0.0),
            float(g("relaxation_time_s") or param("response.inactive_time_s")), float(g("friction_static")), float(g("friction_kinetic")),
            g("slip_transition_velocity_mps"))
    s = cfg.ignore_slot
    if s:
        neutral = {"compliance_pa_inv": dict(c_o=param("ablation.compliance"), cs_o=param("ablation.compliance") * (2 - nu) * 2 * (1 + nu) / (1 - nu ** 2)),
                   "damping_gain": dict(beta=param("ablation.damping")), "damping_rate_exponent": dict(alpha=param("ablation.alpha")),
                   "recovery_time_s": dict(tau_rec=param("ablation.recovery")), "relaxation_fraction": dict(f_rel=param("ablation.relaxation")),
                   "relaxation_time_s": dict(tau_rel=param("ablation.neutral_scale")), "friction_static": dict(mu_s=param("ablation.neutral_scale")),
                   "friction_kinetic": dict(mu_k=param("ablation.friction_kinetic"))}
        m = replace(m, **neutral[s])
        if s == "compliance_pa_inv":
            m.rigid = False
    if cfg.collinear_tau:
        shared = math.sqrt(m.tau_rec * m.tau_rel)
        m = replace(m, tau_rec=shared, tau_rel=shared)
    return m


# ---------------------------------------------------------------- physics pieces

_A, _D0 = FP.CONSTANTS["static_stiffness"]["a_n"], FP.CONSTANTS["static_stiffness"]["d0_m"]
_VE = FP.CONSTANTS["viscoelastic"]


def finger_force(d):
    return _A * np.expm1(np.maximum(d, 0.0) / _D0)


def finger_stiffness(d):
    return _A / _D0 * np.exp(np.maximum(d, 0.0) / _D0)


def object_force(d, c_o, R):
    return (4.0 / 3.0) / c_o * math.sqrt(R) * np.maximum(d, 0.0) ** 1.5


def object_stiffness(d, c_o, R):
    return 2.0 / c_o * math.sqrt(R) * np.sqrt(np.maximum(d, 0.0))


def split_indentation(delta, mat: Mat, R):
    """(d_f, d_o) with F_f(d_f) = F_o(d_o), d_f + d_o = delta (>= 0); rigid -> d_o = 0."""
    delta = np.maximum(np.asarray(delta, float), 0.0)
    if mat.rigid:
        return delta.copy(), np.zeros_like(delta)
    lo, hi = np.zeros_like(delta), delta.copy()
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        f = finger_force(mid) - object_force(delta - mid, mat.c_o, R)
        lo = np.where(f < 0, mid, lo)
        hi = np.where(f < 0, hi, mid)
    d_f = 0.5 * (lo + hi)
    return d_f, delta - d_f


def rate_target(rate, alpha):
    return np.sign(rate) * np.minimum(FP.CONSTANTS["viscoelastic"]["w_clip"], (np.abs(rate) / FP.CONSTANTS["viscoelastic"]["v_ref_mps"]) ** alpha)


# ---------------------------------------------------------------- inner integration states

@dataclass
class Kinematics:
    """Everything the generator needs from layer 1 / layer 2 for one kinematic record."""

    name: str
    action_type: str                      # press | stroke
    t_inner: np.ndarray                   # integration grid
    delta_inner: np.ndarray               # nominal indentation (m) on the grid, >= 0
    rate_inner: np.ndarray                # d delta / dt (m/s), analytic program rate
    slide_inner: np.ndarray               # lateral offset along the stroke (m), 0 for presses
    slide_rate_inner: np.ndarray
    t_cam: np.ndarray                     # camera exposure times
    delta_cam: np.ndarray
    rate_cam: np.ndarray
    slide_cam: np.ndarray
    slide_rate_cam: np.ndarray
    r_eq: float
    frames: dict = field(default_factory=dict)     # layer 2 camera frame table
    record_dir: Path | None = None
    pose: np.ndarray | None = None        # (T, 7)
    stroke_dir_world: np.ndarray | None = None
    scenario: dict = field(default_factory=dict)


def _forces(kin: Kinematics, mat: Mat, t, delta, rate, slide, slide_rate, sample_idx):
    """Fn and |Ft| on the integration grid, then sampled at the camera times by exact propagation.

    ``sample_idx[k]`` is the last grid step at or before camera time k."""
    R = kin.r_eq
    d_f, d_o = split_indentation(delta, mat, R)
    if mat.rigid:
        share_f = np.ones_like(delta)
    else:
        kf, ko = finger_stiffness(d_f), object_stiffness(d_o, mat.c_o, R)
        share_f = np.where(kf + ko > 0, ko / np.maximum(kf + ko, 1e-30), 0.0)
    rf, ro = rate * share_f, rate * (1.0 - share_f)
    s_f = rate_target(rf, _VE["alpha"])
    s_o = rate_target(ro, mat.alpha) if mat.beta > 0 else np.zeros_like(rate)
    n = len(t)
    w_f, w_o = np.zeros(n), np.zeros(n)
    ef = math.exp(-DT_INNER / _VE["tau_s"])
    eo = math.exp(-DT_INNER / mat.tau_rec)
    for i in range(1, n):
        w_f[i] = s_f[i] + (w_f[i - 1] - s_f[i]) * ef
        w_o[i] = s_o[i] + (w_o[i - 1] - s_o[i]) * eo
    return d_f, d_o, s_f, s_o, w_f, w_o


def _contact_clock(delta):
    """Time index of the start of the current contact (-1 outside contact)."""
    start, out = -1, np.full(len(delta), -1)
    for i, d in enumerate(delta):
        if d > 0:
            if start < 0:
                start = i
            out[i] = start
        else:
            start = -1
    return out


def normal_force_at(kin: Kinematics, mat: Mat, t_s, delta_s, rate_s, *, inner=None):
    """Fn at arbitrary times ``t_s`` (camera clock): static part from the exact delta there, rate
    states propagated exactly from the previous integration step, relaxation in closed form."""
    if inner is None:
        inner = _forces(kin, mat, kin.t_inner, kin.delta_inner, kin.rate_inner, kin.slide_inner,
                        kin.slide_rate_inner, None)
    _, _, _, _, w_f, w_o = inner
    t_s = np.asarray(t_s, float)
    idx = np.clip(np.searchsorted(kin.t_inner, t_s, side="right") - 1, 0, len(kin.t_inner) - 1)
    d_f, d_o = split_indentation(delta_s, mat, kin.r_eq)
    if mat.rigid:
        share_f = np.ones_like(d_f)
    else:
        kf, ko = finger_stiffness(d_f), object_stiffness(d_o, mat.c_o, kin.r_eq)
        share_f = np.where(kf + ko > 0, ko / np.maximum(kf + ko, 1e-30), 0.0)
    s_f = rate_target(rate_s * share_f, _VE["alpha"])
    s_o = rate_target(rate_s * (1 - share_f), mat.alpha) if mat.beta > 0 else np.zeros_like(rate_s)
    dt = t_s - kin.t_inner[idx]
    wf = s_f + (w_f[idx] - s_f) * np.exp(-dt / _VE["tau_s"])
    wo = s_o + (w_o[idx] - s_o) * np.exp(-dt / mat.tau_rec)
    m = np.maximum(0.0, 1 + _VE["beta"] * wf) * np.maximum(0.0, 1 + mat.beta * wo)
    start_inner = _contact_clock(kin.delta_inner)
    onset = np.where(start_inner[idx] >= 0, kin.t_inner[np.maximum(start_inner[idx], 0)], np.nan)
    # contact that began between the grid step and t_s
    onset = np.where(np.isnan(onset) & (delta_s > 0), t_s, onset)
    t_c = np.where(delta_s > 0, t_s - onset, 0.0)
    relax_f = FP.slow_relaxation(t_c)
    relax_o = 1.0 - mat.f_rel * (1.0 - np.exp(-t_c / mat.tau_rel))
    fn = finger_force(d_f) * m * relax_f * relax_o
    fn = np.where(delta_s > 0, fn, 0.0)
    return fn, d_f, a_contact(delta_s, kin.r_eq)


def a_contact(delta, R):
    return np.sqrt(R * np.maximum(delta, 0.0))


def tangential_force_at(kin: Kinematics, mat: Mat, fn_cam):
    """|Ft| along the stroke (force on the gel opposes its motion), stick-slip on the integration grid,
    sampled at the camera times from the last grid step plus the slide since then (stick)."""
    if kin.action_type != "stroke":
        return np.zeros_like(fn_cam)
    fn_inner, _, _ = normal_force_at(kin, mat, kin.t_inner, kin.delta_inner, kin.rate_inner)
    cs_gel = (2 - GEL_NU) / (GEL_E_PA / (2 * (1 + GEL_NU)))
    a_in = a_contact(kin.delta_inner, kin.r_eq)
    k_t = 8.0 * a_in / (cs_gel + mat.cs_o)

    def mu_slide(v):
        if mat.v_s is None:
            return mat.mu_k
        return mat.mu_k + (mat.mu_s - mat.mu_k) * math.exp(-(abs(v) / mat.v_s) ** 2)

    n = len(kin.t_inner)
    ft = np.zeros(n)
    stretch, sliding = 0.0, False
    for i in range(1, n):
        if kin.delta_inner[i] <= 0 or k_t[i] <= 0:
            stretch, sliding = 0.0, False
            continue
        stretch += kin.slide_inner[i] - kin.slide_inner[i - 1]
        trial = k_t[i] * stretch
        limit = (mu_slide(kin.slide_rate_inner[i]) if sliding else mat.mu_s) * fn_inner[i]
        if abs(trial) > limit:
            sliding = True
            trial = math.copysign(mu_slide(kin.slide_rate_inner[i]) * fn_inner[i], trial)
            stretch = trial / k_t[i]
        elif kin.slide_rate_inner[i] == 0:
            sliding = False
        ft[i] = trial
    idx = np.clip(np.searchsorted(kin.t_inner, kin.t_cam, side="right") - 1, 0, n - 1)
    extra = kin.slide_cam - kin.slide_inner[idx]
    a_c = a_contact(kin.delta_cam, kin.r_eq)
    kt_c = 8.0 * a_c / (cs_gel + mat.cs_o)
    out = ft[idx] + kt_c * extra
    lim = np.array([mu_slide(v) for v in kin.slide_rate_cam]) * fn_cam
    out = np.clip(out, -np.maximum(lim, 0), np.maximum(lim, 0))
    return np.where(kin.delta_cam > 0, out, 0.0)


# ---------------------------------------------------------------- kinematic records (layer 1 + layer 2)

PRESS_ANGLES_DEG = tuple(param("motion.press_angles_deg"))
PRESS_DEPTHS_M = tuple(param("motion.press_depths_m"))
PRESS_RATES_MPS = tuple(param("motion.press_rates_mps"))
HOLD_S = param("motion.hold_s")
SHORT_HOLD_S = param("motion.short_hold_s")
SHORT_HOLD_DEPTH_M = param("motion.short_hold_depth_m")
SHORT_HOLD_RATE_MPS = param("motion.short_hold_rate_mps")
STROKE_LENGTH_M = param("motion.stroke_length_m")
COULOMB_LIMIT_FRAC = param("motion.coulomb_limit_frac")
MIN_COULOMB_FRAMES = param("motion.min_coulomb_frames")
STROKE_RATES_MPS = tuple(param("motion.stroke_rates_mps"))
STROKE_DIRECTIONS = tuple(map(tuple, param("motion.stroke_directions")))


def press_scenarios():
    from world.scenarios import BallPressScenario, PressProgram

    main = [BallPressScenario(a, PressProgram(depth_m=d, press_rate_mps=r, hold_s=HOLD_S))
            for a in PRESS_ANGLES_DEG for d in PRESS_DEPTHS_M for r in PRESS_RATES_MPS]
    short = [BallPressScenario(a, PressProgram(depth_m=SHORT_HOLD_DEPTH_M, press_rate_mps=SHORT_HOLD_RATE_MPS,
                                               hold_s=SHORT_HOLD_S)) for a in PRESS_ANGLES_DEG]
    return main + short


def stroke_scenarios():
    from world.scenarios import BallStrokeScenario, StrokeProgram

    return [BallStrokeScenario(param("motion.stroke_angle_deg"), StrokeProgram(depth_m=param("motion.stroke_depth_m"), length_m=STROKE_LENGTH_M, stroke_rate_mps=v,
                                                  press_rate_mps=param("motion.stroke_press_rate_mps")),
                               direction_world=d, follow_surface=True)
            for v in STROKE_RATES_MPS for d in STROKE_DIRECTIONS]


def kinematic_name(scenario) -> str:
    if hasattr(scenario, "direction_world"):
        return scenario.name
    p = scenario.program
    return (f"ballpress_angle{scenario.contact_angle_deg:+g}_depth{p.depth_m * 1e3:g}mm_v{p.press_rate_mps * 1e3:g}"
            f"_hold{p.hold_s:g}s")


def build_kinematics(scenario, grid, records_root: Path, *, fps: float | None = None) -> Kinematics:
    """Camera-clock layer 1 record + layer 2 record (saved under ``records_root/<name>``) and the
    analytic integration inner grid. The inner grid's indentation is layer 1's own gel-to-ball distance at
    the analytic poses; its rate is the analytic program rate."""
    from contact_field.objects import Sphere
    from contact_field.run import compute_record
    from world.camera_clock import FPS, camera_clock_record, camera_clock_stroke_record, stroke_kinematics
    from world.run import BallPressWorld, BallStrokeWorld
    from world.trajectory import duration_s, gap_at, program_rate, stroke_duration_s

    fps = fps or FPS
    stroke = hasattr(scenario, "direction_world")
    world = BallStrokeWorld(scenario) if stroke else BallPressWorld(scenario)
    program = world.stroke_program if stroke else world.program
    t_end = stroke_duration_s(program) if stroke else duration_s(program)
    t_cam = np.arange(int(np.floor(t_end * fps)) + 1) / fps
    t_cam = t_cam[t_cam < t_end]
    record = (camera_clock_stroke_record(world, program, t_cam) if stroke
              else camera_clock_record(world, program, t_cam))
    record.metadata["clock"]["fps"] = fps
    obj = Sphere.from_ball(scenario.ball)
    field_rec = compute_record(record, grid, obj, gel_vertices_body=world.fingertip.vertices_m("gel"))
    name = kinematic_name(scenario) + ("" if fps == FPS else f"_fps{fps:g}")
    out = records_root / name
    record.save(out)
    field_rec.metadata["acceptance"] = {"note": "camera-clock record for layer 3; gates run in the tests"}
    field_rec.save(out)

    t_in = np.arange(int(np.floor(t_end / DT_INNER)) + 1) * DT_INNER
    if stroke:
        gap_in, off_in, _, g_rate_in, o_rate_in, pos_in, _ = stroke_kinematics(world, program, t_in)
        _, off_cam, _, g_rate_cam, o_rate_cam, _, _ = stroke_kinematics(world, program, t_cam)
    else:
        gap_in, _ = gap_at(program, t_in)
        g_rate_in, _ = program_rate(program, t_in)
        pos_in = np.array([world.body_position(float(g)) for g in gap_in])
        off_in = o_rate_in = np.zeros_like(t_in)
        g_rate_cam, _ = program_rate(program, t_cam)
        off_cam = np.zeros_like(t_cam)
        o_rate_cam = np.zeros_like(t_cam)
    delta_in = np.maximum(-np.array([world.sphere_distance(world._gel, p) for p in pos_in]), 0.0)
    delta_cam = np.maximum(-record.commanded_gap_m, 0.0)
    fr = field_rec.tables["frames"]
    contact = np.asarray(fr["contact_visible"], bool)
    r_eq = float(np.nanmean(np.asarray(fr["r_eq_m"], float)[contact]))
    from episode_contract.frames import pose_body

    return Kinematics(name, "stroke" if stroke else "press", t_in, delta_in, -g_rate_in, off_in, o_rate_in,
                      t_cam, delta_cam, -g_rate_cam, off_cam, o_rate_cam, r_eq, fr, out.resolve(),
                      pose_body({"fingertip_pos_m": record.fingertip_pos_m,
                                 "fingertip_quat_wxyz": record.fingertip_quat_wxyz}),
                      world._direction.copy() if stroke else None, scenario.to_dict())


# ---------------------------------------------------------------- outputs

def _quat_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def clean_forces(kin: Kinematics, mat: Mat):
    """Noise-free Fn and signed Ft (along the stroke; force on the gel) at the camera times."""
    fn, d_f, a = normal_force_at(kin, mat, kin.t_cam, kin.delta_cam, kin.rate_cam)
    ft = -tangential_force_at(kin, mat, fn)                # friction on the gel opposes its motion
    return fn, ft, d_f, a


def marker_fields(kin: Kinematics, layout, ft, d_f, a):
    """(disp_px (T, M, 2), disp_surface_m (T, M, 3)) on the camera clock."""
    from contact_field.points import body_to_uv, camera_frame_body
    camera_frame = camera_frame_body()

    from .hertz_gel import _radial_fields

    fr = kin.frames
    T, M = len(kin.t_cam), layout.uv_full.shape[0]
    disp_px = np.zeros((T, M, 2))
    disp_m = np.zeros((T, M, 3))
    ref, valid = layout.ref_surface_body_m, layout.valid
    cs_gel = (2 - GEL_NU) / (GEL_E_PA / (2 * (1 + GEL_NU)))
    contact = np.asarray(fr["contact_visible"], bool) & (kin.delta_cam > 0)
    for i in np.flatnonzero(contact):
        R = _quat_matrix(kin.pose[i, 3:])
        c = np.array([fr[f"contact_point_{ax}_b"][i] for ax in "xyz"], float)
        n_b = R.T @ np.array([fr[f"normal_contact_{ax}"][i] for ax in "xyz"], float)
        rel = ref[valid] - c
        rel_t = rel - (rel @ n_b)[:, None] * n_b
        r = np.linalg.norm(rel_t, axis=1)
        unit = rel_t / np.maximum(r, 1e-12)[:, None]
        u_r, u_z = _radial_fields(r, a[i], d_f[i], GEL_NU, GEL_THICKNESS_M, param("response.bulge_coeff"))
        u = u_r[:, None] * unit + u_z[:, None] * n_b[None, :]
        if kin.stroke_dir_world is not None and ft[i] != 0.0 and a[i] > 0:
            f_vec_b = R.T @ (ft[i] * kin.stroke_dir_world)
            decay = np.where(r <= a[i], 1.0, (2.0 / np.pi) * np.arcsin(a[i] / np.maximum(r, a[i])))
            u = u + decay[:, None] * (f_vec_b * cs_gel / (8.0 * a[i]))[None, :]
        disp_px[i, valid] = body_to_uv(ref[valid] + u, frame=camera_frame) - layout.uv_full[valid]
        disp_m[i, valid] = u
    return disp_px, disp_m


def tactile_output(kin: Kinematics, layout, mat: Mat, cfg: GenConfig, rng):
    from episode_contract.tactile_out import TactileOut

    fn, ft, d_f, a = clean_forces(kin, mat)
    fr = kin.frames
    T = len(kin.t_cam)
    contact = np.asarray(fr["contact_visible"], bool)
    n_w = np.column_stack([np.asarray(fr[f"normal_contact_{ax}"], float) for ax in "xyz"])
    t1 = np.column_stack([np.asarray(fr[f"t1_{ax}"], float) for ax in "xyz"])
    t2 = np.column_stack([np.asarray(fr[f"t2_{ax}"], float) for ax in "xyz"])
    f_world = np.zeros((T, 3))
    f_world[contact] = fn[contact, None] * n_w[contact]
    if kin.stroke_dir_world is not None:
        f_world[contact] += ft[contact, None] * kin.stroke_dir_world[None, :]
    fc = np.full((T, 3), np.nan)
    fc[contact, 0] = np.einsum("ij,ij->i", f_world[contact], n_w[contact])
    fc[contact, 1] = np.einsum("ij,ij->i", f_world[contact], t1[contact])
    fc[contact, 2] = np.einsum("ij,ij->i", f_world[contact], t2[contact])
    disp_px, disp_m = marker_fields(kin, layout, ft, d_f, a)
    if cfg.noise:
        fc[contact] += rng.normal(0.0, cfg.sigma_f_n, (int(contact.sum()), 3))
        disp_px[:, layout.valid] += rng.normal(0.0, cfg.sigma_px, disp_px[:, layout.valid].shape)
    fb = np.zeros((T, 3))
    for i in np.flatnonzero(contact):
        fb[i] = _quat_matrix(kin.pose[i, 3:]).T @ (fc[i, 0] * n_w[i] + fc[i, 1] * t1[i] + fc[i, 2] * t2[i])
    out = TactileOut(kin.t_cam.copy(), fb, fc, disp_px, np.tile(layout.valid, (T, 1)), disp_m)
    return out, int(np.sum(contact & (fn == 0.0))), int(coulomb_limit_mask(kin, mat, fn, ft).sum())


def coulomb_limit_mask(kin: Kinematics, mat: Mat, fn, ft) -> np.ndarray:
    """Frames whose tangential force is at the configured kinetic Coulomb limit (clean forces)."""
    contact = np.asarray(kin.frames["contact_visible"], bool) & (fn > 0)
    return contact & (np.abs(ft) >= COULOMB_LIMIT_FRAC * mat.mu_k * fn)


def make_episode(kin: Kinematics, a, layout, cfg: GenConfig = GenConfig(), seed: int = param("matrix.default_seed")):
    from episode_contract import episode_v2_from_record

    rng = np.random.default_rng(seed)
    out, zero, coulomb = tactile_output(kin, layout, material_view(a, cfg), cfg, rng)
    prog = kin.scenario.get("program", {})
    tags = {"kinematics": kin.name, "action": kin.action_type, "seed": seed,
            "probe": "rigid sphere geometry with a synthetic material response",
            "zero_force_in_contact_frames": zero, "coulomb_limit_frames": coulomb,
            "hold_s": kin.scenario.get("program", {}).get("hold_s"), "r_eq_m_constant": kin.r_eq,
            "angle_deg": kin.scenario.get("contact_angle_deg"), "depth_m": prog.get("depth_m"),
            "rate_mps": prog.get("press_rate_mps") if kin.action_type == "press" else prog.get("stroke_rate_mps"),
            "generator_config": {"sigma_f_n": cfg.sigma_f_n, "sigma_px": cfg.sigma_px, "noise": cfg.noise,
                                 "ignore_slot": cfg.ignore_slot, "collinear_tau": cfg.collinear_tau}}
    return episode_v2_from_record(kin.record_dir, a, episode_id=f"{a.material_id}__{kin.name}",
                                  action_type=kin.action_type, out=out, generator=MODEL_ID, tags=tags)


def build_all_kinematics(grid, records_root: Path):
    return [build_kinematics(s, grid, records_root) for s in press_scenarios() + stroke_scenarios()]


def main(argv=None) -> int:
    import argparse
    import time

    from contact_field.run import default_grid
    from episode_contract import EpisodeV2
    from episode_contract.markers import marker_layout

    from .library import synthetic_materials_a

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="generate the configured trajectory and material matrix")
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    args = parser.parse_args(argv)
    if not args.matrix:
        parser.error("only --matrix is implemented")
    from benchmark.provenance import specification, seal
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("matrix generation needs an empty output root")
    spec = specification()
    args.out.mkdir(parents=True, exist_ok=True)
    import json
    (args.out / "inputs.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    t0 = time.perf_counter()
    grid = default_grid(param("geometry.grid.binning"))
    layout = marker_layout(grid)
    kins = build_all_kinematics(grid, args.out / "records")
    print(f"kinematic records: {len(kins)}  ({time.perf_counter() - t0:.0f} s)")
    n, zero = 0, 0
    for k, kin in enumerate(kins):
        for m, a in enumerate(synthetic_materials_a()):
            ep = make_episode(kin, a, layout, seed=param("matrix.seed_stride") * k + m)
            ep.save(args.out / "episodes" / ep.episode_id)
            zero += ep.tags["zero_force_in_contact_frames"]
            n += 1
        print(f"generated {n} episodes ({time.perf_counter() - t0:.0f} s)")
    print(f"episodes written: {n}  zero-force-in-contact frames: {zero}  ({time.perf_counter() - t0:.0f} s)")
    bad = 0
    for d in sorted((args.out / "episodes").iterdir()):
        try:
            EpisodeV2.load(d)
        except Exception as exc:                                     # report, never hide
            bad += 1
            print(f"LOAD FAILED {d.name}: {exc}")
    print(f"v2 load-time validation: {n - bad}/{n} episodes pass  ({time.perf_counter() - t0:.0f} s)")
    if bad:
        return 1
    seal(args.out / "episodes", spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



def load_kinematics(record_dir: Path) -> Kinematics:
    """Rebuild ``Kinematics`` from a saved camera-clock record (layer 1 + layer 2 v2) without
    re-running layer 2. The integration inner indentation is recomputed from layer 1's analytic poses,
    so the generator, the oracle and the gates all see the same series as at build time."""
    import json

    from contact_field.replay import load_record, load_world
    from episode_contract.frames import pose_body
    from world.run import BallPressWorld, BallStrokeWorld
    from world.camera_clock import stroke_kinematics
    from world.trajectory import gap_at, program_rate

    record_dir = Path(record_dir)
    rec = load_record(record_dir)
    world_arr = load_world(record_dir)
    world_meta = json.loads((record_dir / "world.json").read_text(encoding="utf-8"))
    sc = world_meta["scenario"]
    from world.scenarios import BallPressScenario, BallStrokeScenario, PressProgram, StrokeProgram

    if sc.get("program_type") == "ball_stroke":
        scenario = BallStrokeScenario(sc["contact_angle_deg"], StrokeProgram(**sc["program"]),
                                      direction_world=sc.get("direction_world", (1.0, 0.0, 0.0)),
                                      follow_surface=bool(world_meta.get("follow_surface", True)))
        world, stroke = BallStrokeWorld(scenario), True
    else:
        scenario = BallPressScenario(sc["contact_angle_deg"], PressProgram(**sc["program"]))
        world, stroke = BallPressWorld(scenario), False
    program = world.stroke_program if stroke else world.program
    from world.trajectory import duration_s, stroke_duration_s
    t_end = stroke_duration_s(program) if stroke else duration_s(program)
    t_in = np.arange(int(np.floor(t_end / DT_INNER)) + 1) * DT_INNER
    t_cam = np.asarray(world_arr["t_s"], float)
    if stroke:
        _, off_in, _, g_rate_in, o_rate_in, pos_in, _ = stroke_kinematics(world, program, t_in)
        _, off_cam, _, g_rate_cam, o_rate_cam, _, _ = stroke_kinematics(world, program, t_cam)
    else:
        gap_in, _ = gap_at(program, t_in)
        g_rate_in, _ = program_rate(program, t_in)
        pos_in = np.array([world.body_position(float(g)) for g in gap_in])
        off_in = o_rate_in = np.zeros_like(t_in)
        g_rate_cam, _ = program_rate(program, t_cam)
        off_cam = o_rate_cam = np.zeros_like(t_cam)
    delta_in = np.maximum(-np.array([world.sphere_distance(world._gel, p) for p in pos_in]), 0.0)
    delta_cam = np.maximum(-np.asarray(world_arr["commanded_gap_m"], float), 0.0)
    fr = rec.tables["frames"]
    contact = np.asarray(fr["contact_visible"], bool)
    r_eq = float(np.nanmean(np.asarray(fr["r_eq_m"], float)[contact]))
    return Kinematics(record_dir.name, "stroke" if stroke else "press", t_in, delta_in, -g_rate_in, off_in,
                      o_rate_in, t_cam, delta_cam, -g_rate_cam, off_cam, o_rate_cam, r_eq, fr, record_dir.resolve(),
                      pose_body(world_arr), world._direction.copy() if stroke else None, scenario.to_dict())
