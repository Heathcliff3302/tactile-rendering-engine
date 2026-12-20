"""Synthetic material fixtures and probe motions for numerical tests."""

from __future__ import annotations
from tre_config import param

import numpy as np

from episode_contract import MaterialCard, Param, ProbeGeometry, Query, SensorCard

from .hertz_gel import SynthConfig, generate


def synthetic_sensor(*, marker_pitch_m: float = param("plane.marker_pitch_m"), depth: bool = True) -> SensorCard:
    xs = np.arange(-param("plane.half_width_m"), param("plane.half_width_m") + 1e-9, marker_pitch_m)
    ys = np.arange(-param("plane.half_height_m"), param("plane.half_height_m") + 1e-9, marker_pitch_m)
    markers = tuple((float(x), float(y)) for y in ys for x in xs)
    return SensorCard(
        sensor_id="synthetic_plane_v1",
        gel_youngs_modulus_pa=Param(param("plane.youngs_modulus_pa"), "Pa", "assumed", "synthetic flat elastic test field"),
        gel_poisson_ratio=Param(param("plane.poisson_ratio"), "1", "assumed", "numerical test value"),
        gel_thickness_m=Param(param("plane.thickness_m"), "m", "assumed"),
        tip_radius_m=Param(None, "m", "assumed", "flat gel plane in v0"),
        marker_ref_m=markers,
        depth_shape=tuple(param("plane.depth_shape")) if depth else None,
        depth_pitch_m=param("plane.depth_pitch_m") if depth else None,
        frame_rate_hz=param("plane.frame_rate_hz"),
        force_rate_hz=param("plane.force_rate_hz"),
        notes="synthetic stand-in; frames resampled onto the image clock",
    )


def _material(mid, name, category, youngs, nu, mu_s, mu_k, ra=None) -> MaterialCard:
    rigid = youngs is None
    return MaterialCard(
        material_id=mid,
        name=name,
        category=category,
        rigid=rigid,
        youngs_modulus_pa=Param(youngs, "Pa", "synthetic"),
        poisson_ratio=Param(nu, "1", "synthetic"),
        friction_static=Param(mu_s, "1", "synthetic", "against the fingertip gel"),
        friction_kinetic=Param(mu_k, "1", "synthetic", "against the fingertip gel"),
        roughness_ra_m=Param(ra, "m", "synthetic"),
        notes="synthetic material, not a real sample",
    )


def synthetic_materials() -> list[MaterialCard]:
    return [_material(*row) for row in param("materials.planar")]


# Row order: material ID, name, rigid, E (Pa), nu, beta, alpha, tau_rec (s),
# f_rel, tau_rel (s), mu_s, mu_k, slip velocity (m/s), Ra (m), wavelength (m).
SYNTHETIC_A_TABLE = tuple(map(tuple, param("materials.response")))
REFERENCE_MATERIAL = param("materials.reference")
HELDOUT_MATERIALS = tuple(param("materials.held_out"))


def synthetic_materials_a():
    """Build contract A from the configured synthetic materials."""
    from episode_contract.material_a import RESERVED, MaterialA, given, not_applicable, unavailable

    def opt(v, note=""):
        return unavailable("synthetic", "not given in the synthetic table") if v is None else given(v, note=note)

    out = []
    for mid, name, rigid, E, nu, beta, alpha, tau_rec, frel, tau_rel, mus, muk, vs, ra, lam in SYNTHETIC_A_TABLE:
        slots = {
            "rigid": given(rigid),
            "compliance_pa_inv": (not_applicable("rigid") if rigid else
                                  given((1.0 - nu ** 2) / E, note=f"(1 - nu^2) / E with E = {E:g} Pa")),
            "poisson_ratio": given(nu),
            "damping_gain": given(beta),
            "damping_rate_exponent": not_applicable("damping_gain = 0") if beta == 0 else opt(alpha),
            "recovery_time_s": not_applicable("damping_gain = 0") if beta == 0 else opt(tau_rec),
            "relaxation_fraction": given(frel),
            "relaxation_time_s": not_applicable("relaxation_fraction = 0") if frel == 0 else opt(tau_rel),
            "friction_static": given(mus, note="against the fingertip gel"),
            "friction_kinetic": given(muk, note="against the fingertip gel"),
            "slip_transition_velocity_mps": opt(vs),
            "roughness_ra_m": opt(ra),
            "roughness_wavelength_m": opt(lam),
            "vibration_reserved": RESERVED,
        }
        out.append(MaterialA(mid, name, slots, "synthetic material, not a real sample"))
    return out


def press_trajectory(xy_m, depth_max_m, *, rate_mps=param("plane.rate_mps"), hold_s=param("plane.hold_s"), frame_rate_hz=param("plane.frame_rate_hz"),
                     lift_m=param("plane.lift_m")) -> tuple[np.ndarray, np.ndarray]:
    """Approach from ``lift_m`` above first contact, press, hold, retract."""
    dt = 1.0 / frame_rate_hz
    travel = depth_max_m + lift_m
    n_ramp = max(2, int(np.ceil(travel / rate_mps / dt)))
    n_hold = max(1, int(round(hold_s / dt)))
    down = np.linspace(-lift_m, depth_max_m, n_ramp)
    z = np.concatenate([down, np.full(n_hold, depth_max_m), down[::-1]])
    pos = np.column_stack([np.full_like(z, xy_m[0]), np.full_like(z, xy_m[1]), z])
    return np.arange(z.size) * dt, pos


def stroke_trajectory(xy_m, depth_m, direction_rad, length_m, *, speed_mps=param("plane.speed_mps"),
                      rate_mps=param("plane.rate_mps"), frame_rate_hz=param("plane.frame_rate_hz"), lift_m=param("plane.lift_m")):
    """Press to ``depth_m``, slide ``length_m`` along ``direction_rad``, retract."""
    dt = 1.0 / frame_rate_hz
    n_ramp = max(2, int(np.ceil((depth_m + lift_m) / rate_mps / dt)))
    n_slide = max(2, int(np.ceil(length_m / speed_mps / dt)))
    down = np.linspace(-lift_m, depth_m, n_ramp)
    s = np.linspace(0.0, length_m, n_slide)
    unit = np.array([np.cos(direction_rad), np.sin(direction_rad)])
    start = np.asarray(xy_m, dtype=np.float64)
    end = start + unit * length_m
    xy = np.vstack([np.tile(start, (n_ramp, 1)), start + s[:, None] * unit, np.tile(end, (n_ramp, 1))])
    z = np.concatenate([down, np.full(n_slide, depth_m), down[::-1]])
    pos = np.column_stack([xy, z])
    return np.arange(z.size) * dt, pos


def location_cell(xy_m, *, half_x=param("plane.cell_half_x_m"), half_y=param("plane.cell_half_y_m"), cols=param("plane.cols"), rows=param("plane.rows")) -> str:
    cx = int(np.clip((xy_m[0] + half_x) / (2 * half_x) * cols, 0, cols - 1))
    cy = int(np.clip((xy_m[1] + half_y) / (2 * half_y) * rows, 0, rows - 1))
    return f"r{cy}c{cx}"


def make_dataset(*, seed=param("plane.seed"), presses_per_material=param("plane.presses_per_material"), strokes_per_material=param("plane.strokes_per_material"),
                 materials=None, sensor=None, probe_radius_m=param("plane.probe_radius_m"),
                 config: SynthConfig = SynthConfig()):
    """A small synthetic dataset over every material, both action types."""
    rng = np.random.default_rng(seed)
    sensor = sensor or synthetic_sensor()
    materials = materials or synthetic_materials()
    probe = ProbeGeometry("sphere", probe_radius_m)
    episodes = []
    for material in materials:
        for k in range(presses_per_material + strokes_per_material):
            xy = rng.uniform([-param("plane.cell_half_x_m"), -param("plane.cell_half_y_m")], [param("plane.cell_half_x_m"), param("plane.cell_half_y_m")])
            if k < presses_per_material:
                action = "press"
                t, pos = press_trajectory(xy, rng.uniform(*param("plane.press_depth_m")),
                                          frame_rate_hz=sensor.frame_rate_hz)
            else:
                action = "stroke"
                t, pos = stroke_trajectory(xy, rng.uniform(*param("plane.stroke_depth_m")), rng.uniform(0, 2 * np.pi),
                                           rng.uniform(*param("plane.stroke_length_m")), frame_rate_hz=sensor.frame_rate_hz)
            query = Query(
                episode_id=f"{material.material_id}_{action}_{k:03d}",
                action_type=action, material=material, sensor=sensor, probe=probe,
                t_s=t, probe_pos_m=pos,
            )
            tags = {"location_cell": location_cell(xy), "seed": seed}
            episodes.append(generate(query, rng, config, tags=tags))
    return episodes
