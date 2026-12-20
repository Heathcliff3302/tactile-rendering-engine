"""Material sensitivity for L3-G6.

Test each slot on the declared subset of phases, using the reference material
and clean responses. Report weak effects and the joint singular spectrum
separately. A single-slot ablation should suppress its corresponding effect.
"""

from __future__ import annotations
from tre_config import param

import math

import numpy as np

from synth.layer3_gen import SIGMA_F_N, clean_forces, coulomb_limit_mask, material_view

G6_SIGMA_MULT = param("validation.g6_sigma_mult")
G6_MIN_SINGULAR = param("validation.g6_min_singular")
G6_LOG_STEP = param("validation.g6_log_step")
DEEP_M = param("validation.deep_m")
# slot, perturbation, action, full-pool phases, declared subset (depth filter, phases)
SINGLE = (
    ("compliance_pa_inv", "gain", "press", ("contact",), (None, ("contact",))),
    ("damping_gain", "gain", "press", ("pressing",), (None, ("pressing",))),
    ("damping_rate_exponent", "large_increment", "press", ("pressing",), (None, ("pressing",))),
    ("recovery_time_s", "gain", "press", ("holding", "releasing"), (DEEP_M, ("holding", "releasing"))),
    ("relaxation_fraction", "small_increment", "press", ("holding",), (None, ("holding",))),
    ("relaxation_time_s", "gain", "press", ("holding",), (DEEP_M, ("holding", "releasing"))),
    ("friction_static", "large_increment", "stroke", ("sliding",), (None, ("sliding",))),
    ("friction_kinetic", "small_increment", "stroke", ("sliding",), (None, ("coulomb_limit",))),
)
JOINT = ("compliance_pa_inv", "damping_gain", "damping_rate_exponent", "recovery_time_s",
         "relaxation_fraction", "relaxation_time_s")
#: Slots that carry a pass/fail gate.
STRONG = ("compliance_pa_inv", "damping_gain", "relaxation_fraction", "friction_static", "friction_kinetic")
#: Reported separately by depth.
WEAK = ("damping_rate_exponent", "recovery_time_s", "relaxation_time_s")
JOINT_STATUS = "report_only"
EXCLUDED = {"roughness_ra_m": "v1 has no vibration output: not identifiable",
            "roughness_wavelength_m": "v1 has no vibration output: not identifiable",
            "slip_transition_velocity_mps": "weakly identifiable (limited speed coverage); report only"}


def _depth(kin) -> float:
    return float(kin.scenario.get("program", {}).get("depth_m"))


def _phase_mask(kin, phases, base_mat=None) -> np.ndarray:
    from episode_contract import contact_b

    b, _ = contact_b.from_frame_table(kin.frames)
    col = {n: i for i, n in enumerate(contact_b.COLUMN_NAMES)}
    contact = b[:, col["contact_present"]] > 0
    mask = np.zeros(len(kin.t_cam), bool)
    for ph in phases:
        if ph == "contact":
            mask |= contact
        elif ph == "sliding":
            mask |= b[:, col["tangential_sliding"]] > 0
        elif ph == "coulomb_limit":
            fn, ft, _, _ = clean_forces(kin, base_mat)
            mask |= coulomb_limit_mask(kin, base_mat, fn, ft)
        else:
            mask |= b[:, col[f"normal_state_{ph}"]] > 0
    return mask & contact & (kin.delta_cam > 0)


def perturb_a(a, slot, value_fn):
    """A copy of material A with one given slot changed (re-validated by the contract)."""
    from episode_contract.material_a import MaterialA, given

    sv = a.slots[slot]
    if sv.status != "given":
        raise ValueError(f"{slot} is not given on {a.material_id}")
    slots = dict(a.slots)
    slots[slot] = given(value_fn(sv.value), sv.provenance, sv.note)
    return MaterialA(a.material_id, a.name, slots, a.notes)


_SINGLE_FN = {
    "gain": lambda value: value * param("sensitivity.gain"),
    "large_increment": lambda value: value + param("sensitivity.large_increment"),
    "small_increment": lambda value: value + param("sensitivity.small_increment"),
}


def _output(kin, a, cfg, channel):
    fn, ft, _, _ = clean_forces(kin, material_view(a, cfg))
    return fn if channel == "Fn" else ft


def _ratio(kins, a_ref, a_p, cfg, channel, phases, depth=None):
    base_mat = material_view(a_ref, cfg)
    diffs = []
    for kin in kins:
        if depth is not None and not math.isclose(_depth(kin), depth):
            continue
        m = _phase_mask(kin, phases, base_mat)
        if m.any():
            diffs.append(_output(kin, a_p, cfg, channel)[m] - _output(kin, a_ref, cfg, channel)[m])
    if not diffs:
        return 0.0, 0
    d = np.concatenate(diffs)
    return float(np.sqrt(np.mean(d ** 2)) / SIGMA_F_N), int(d.size)


def g6_single(kins_press, kins_stroke, a_ref, cfg=None, *, only_slot=None) -> dict:
    from synth.layer3_gen import GenConfig

    cfg = cfg or GenConfig(noise=False)
    out = {}
    for slot, how, action, full_phases, (depth, sub_phases) in SINGLE:
        if only_slot is not None and slot != only_slot:
            continue
        kins = kins_press if action == "press" else kins_stroke
        channel = "Fn" if action == "press" else "Ft"
        a_p = perturb_a(a_ref, slot, _SINGLE_FN[how])
        ratio, frames = _ratio(kins, a_ref, a_p, cfg, channel, sub_phases, depth)
        full, full_frames = _ratio(kins, a_ref, a_p, cfg, channel, full_phases)
        per_depth = {}
        if action == "press":
            for dep in sorted({_depth(k) for k in kins}):
                r, f = _ratio(kins, a_ref, a_p, cfg, channel, sub_phases, dep)
                per_depth[f"{dep * 1e3:g}mm"] = {"ratio_sigma": r, "frames": f}
        if slot in STRONG:
            status = "pass" if ratio >= G6_SIGMA_MULT else "fail"
        else:
            status = JOINT_STATUS
        out[slot] = {"perturbation": how, "action": action, "channel": channel,
                     "subset": {"depth_m": depth, "phases": list(sub_phases)}, "frames": frames,
                     "ratio_sigma": ratio, "status": status, "gated": slot in STRONG,
                     "full_pool": {"phases": list(full_phases), "frames": full_frames, "ratio_sigma": full},
                     "per_depth": per_depth}
    return out


def g6_joint(kins_press, a_ref, cfg=None) -> dict:
    from synth.layer3_gen import GenConfig

    cfg = cfg or GenConfig(noise=False)
    masks = [_phase_mask(k, ("contact",)) for k in kins_press]
    cols = []
    for slot in JOINT:
        plus = perturb_a(a_ref, slot, lambda v: v * math.exp(+G6_LOG_STEP))
        minus = perturb_a(a_ref, slot, lambda v: v * math.exp(-G6_LOG_STEP))
        cols.append(np.concatenate([(_output(k, plus, cfg, "Fn")[m] - _output(k, minus, cfg, "Fn")[m])
                                    / (2 * G6_LOG_STEP) for k, m in zip(kins_press, masks)]))
    J = np.column_stack(cols)
    N = J.shape[0]
    Jn = J / (SIGMA_F_N * math.sqrt(N))
    _, s, vt = np.linalg.svd(Jn, full_matrices=False)
    return {"slots": list(JOINT), "frames": int(N), "singular_values": [float(x) for x in s],
            "min_singular": float(s.min()), "status": JOINT_STATUS,
            "weakest_direction": dict(zip(JOINT, [float(x) for x in vt[-1]])),
            "column_norms": dict(zip(JOINT, [float(x) for x in np.linalg.norm(Jn, axis=0)])),
            "excluded": EXCLUDED}


def g6(kins_press, kins_stroke, a_ref, cfg=None) -> dict:
    single = g6_single(kins_press, kins_stroke, a_ref, cfg)
    joint = g6_joint(kins_press, a_ref, cfg)
    ok = all(single[s]["status"] == "pass" for s in STRONG)          # strong slots only
    return {"single": single, "joint": joint, "status": "pass" if ok else "fail",
            "gated_slots": list(STRONG), "report_only_slots": list(WEAK), "joint_status": JOINT_STATUS,
            "thresholds": {"sigma_mult": G6_SIGMA_MULT, "log_step": G6_LOG_STEP, "sigma_f_n": SIGMA_F_N},
            "subset_rule": "declared before running; full_pool and per_depth always reported"}
