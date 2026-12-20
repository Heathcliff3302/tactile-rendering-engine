"""Declared synthetic fingertip: a stand-in for real data while the pipeline is built.

This is NOT a model of the real fingertip and nothing it produces is evidence
about one. It exists so the episode format, benchmark and baselines can run
end-to-end before real data is imported. Every episode it writes has
``source = "synthetic"`` and ``generator = MODEL_ID``.

What it models, all on the gel-surface frame:

* normal contact: Hertz for a sphere of effective radius on a half-space, with
  the bonded thin-layer correction of Dimitriadis et al. (2002) on the force;
* gel surface depth u_z: Hertz half-space field (Johnson, Contact Mechanics 3.41a),
  scaled by the gel's share of the total compliance;
* marker radial displacement: Hertz u_r (Johnson 3.41b) plus an outward
  incompressible-bulge term (volume pushed out through an annulus of the
  layer thickness, decaying over one thickness). The bulge is a declared
  heuristic, chosen so the textbook baseline has something real-looking to miss;
* tangential: Mindlin stick stiffness, Coulomb limit with static -> kinetic
  friction once sliding; gel shear displacement uniform inside the contact,
  decaying as (2/pi) asin(a/r) outside (approximation).

Not modelled: viscoelastic relaxation, roughness / texture vibration, tip
curvature in the marker field (markers sit on a flat plane), adhesion.
"""

from __future__ import annotations
from tre_config import param

from dataclasses import dataclass

import numpy as np

from episode_contract import Episode, Query

MODEL_ID = "synthetic_hertz_thinlayer_bulge_v0"

# Dimitriadis et al. 2002, bonded layer, nu ~ 0.5: F = F_hertz * poly(chi), chi = a / h.
_THIN_LAYER_POLY = (1.0, 1.133, 1.283, 0.769, 0.0975)


@dataclass(frozen=True)
class SynthConfig:
    thin_layer: bool = param("plane.thin_layer")
    bulge_coeff: float = param("plane.bulge_coeff")
    marker_noise_m: float = param("plane.marker_noise_m")
    force_noise_n: float = param("plane.force_noise_n")
    depth_noise_m: float = param("plane.depth_noise_m")
    marker_dropout: float = param("plane.marker_dropout")


CLEAN = SynthConfig(marker_noise_m=0.0, force_noise_n=0.0, depth_noise_m=0.0)


def effective_radius(query: Query) -> float:
    inv = 0.0
    if query.probe.kind == "sphere":
        inv += 1.0 / query.probe.radius_m
    tip = query.sensor.tip_radius_m.value
    if tip is not None:
        inv += 1.0 / tip
    if inv == 0.0:
        raise ValueError("plane against a flat gel: Hertz contact is undefined")
    return 1.0 / inv


def _gel_compliances(query: Query, gel_modulus_pa: float | None) -> tuple[float, float]:
    sensor = query.sensor
    youngs = gel_modulus_pa if gel_modulus_pa is not None else sensor.gel_youngs_modulus_pa.value
    if youngs is None:
        raise ValueError("gel modulus unknown: pass gel_modulus_pa explicitly")
    nu = sensor.gel_poisson_ratio.value
    shear = youngs / (2.0 * (1.0 + nu))
    return (1.0 - nu**2) / youngs, (2.0 - nu) / shear


def normal_contact(depth_m, radius_m, c_gel, c_obj, thickness_m, thin_layer):
    """Vectorised over ``depth_m``. Returns contact radius a, normal force, gel share."""
    depth = np.clip(np.asarray(depth_m, dtype=np.float64), 0.0, None)
    e_star = 1.0 / (c_gel + c_obj)
    a = np.sqrt(radius_m * depth)
    force = (4.0 / 3.0) * e_star * np.sqrt(radius_m) * depth**1.5
    if thin_layer and thickness_m is not None:
        chi = a / thickness_m
        force = force * sum(k * chi**i for i, k in enumerate(_THIN_LAYER_POLY))
    share = c_gel / (c_gel + c_obj)
    return a, force, share


def _radial_fields(r, a, gel_depth, nu, thickness_m, bulge_coeff):
    """u_r (outward positive) and u_z (into gel) at radii r for one frame."""
    u_r = np.zeros_like(r)
    u_z = np.zeros_like(r)
    if a <= 0.0:
        return u_r, u_z
    inside = r <= a
    rs = np.maximum(r, 1e-12)
    # u_z: Hertz half-space, written in terms of the gel's own indentation.
    u_z[inside] = gel_depth * (2.0 * a**2 - r[inside] ** 2) / (2.0 * a**2)
    ro = rs[~inside]
    u_z[~inside] = gel_depth / (np.pi * a**2) * (
        (2.0 * a**2 - ro**2) * np.arcsin(a / ro) + a * np.sqrt(ro**2 - a**2))
    # u_r: Hertz (inward for nu < 0.5, zero for an incompressible gel).
    k = (1.0 - 2.0 * nu) / (3.0 * (1.0 - nu)) * 2.0 * gel_depth * a / np.pi
    u_r[inside] = -k / rs[inside] * (1.0 - (1.0 - r[inside] ** 2 / a**2) ** 1.5)
    u_r[~inside] = -k / ro
    # Declared heuristic: incompressible bulge outward through the layer.
    if bulge_coeff and thickness_m:
        volume = bulge_coeff * np.pi * a**2 * gel_depth
        edge = volume / (2.0 * np.pi * a * thickness_m)
        bulge = np.where(inside, edge * r / a,
                         volume / (2.0 * np.pi * rs * thickness_m) * np.exp(-(rs - a) / thickness_m))
        u_r = u_r + bulge
    return u_r, u_z


def tangential_forces(probe_xy, in_contact, normal_force, k_t, mu_s, mu_k):
    """Stateful stick-slip over frames. Returns tangential force (T, 2) on the gel."""
    n_frames = probe_xy.shape[0]
    tangential = np.zeros((n_frames, 2))
    stretch = np.zeros(2)
    mu_limit = mu_s
    for i in range(n_frames):
        if not in_contact[i] or k_t[i] <= 0.0:
            stretch[:] = 0.0
            mu_limit = mu_s
            continue
        step = probe_xy[i] - probe_xy[i - 1] if i > 0 and in_contact[i - 1] else np.zeros(2)
        if not np.any(step):
            mu_limit = mu_s
        stretch = stretch + step
        trial = k_t[i] * stretch
        limit = mu_limit * normal_force[i]
        magnitude = float(np.hypot(*trial))
        if magnitude > limit and magnitude > 0.0:
            trial = trial * (mu_k * normal_force[i] / magnitude)
            mu_limit = mu_k
            stretch = trial / k_t[i]
        tangential[i] = trial
    return tangential


def simulate(query: Query, config: SynthConfig = CLEAN, *, gel_modulus_pa: float | None = None,
             fields: bool = True) -> dict:
    """Noise-free outputs for a query. ``gel_modulus_pa`` overrides the sensor card."""
    sensor, material = query.sensor, query.material
    radius = effective_radius(query)
    c_gel, cs_gel = _gel_compliances(query, gel_modulus_pa)
    c_obj, cs_obj = material.compliance, material.tangential_compliance
    thickness = sensor.gel_thickness_m.value
    depth = query.probe_pos_m[:, 2]
    a, normal, share = normal_contact(depth, radius, c_gel, c_obj, thickness, config.thin_layer)
    in_contact = normal > 0.0
    k_t = 8.0 * a / (cs_gel + cs_obj)
    tangential = tangential_forces(query.probe_pos_m[:, :2], in_contact, normal, k_t,
                                   material.friction_static.value, material.friction_kinetic.value)
    force = np.column_stack([tangential, normal])
    out = {"force_n": force}
    if not fields:
        return out

    markers = query.marker_ref_m
    n_frames = query.n_frames
    disp = np.zeros((n_frames, markers.shape[0], 2))
    grid = sensor.depth_grid_m()
    depth_map = None if grid is None else np.zeros((n_frames, *sensor.depth_shape))
    nu = sensor.gel_poisson_ratio.value
    for i in np.flatnonzero(in_contact):
        centre = query.probe_pos_m[i, :2]
        rel = markers - centre
        r = np.hypot(rel[:, 0], rel[:, 1])
        u_r, _ = _radial_fields(r, a[i], depth[i] * share, nu, thickness, config.bulge_coeff)
        unit = rel / np.maximum(r, 1e-12)[:, None]
        disp[i] = u_r[:, None] * unit
        # Gel shear: the gel's share of the tangential compliance carries the drag.
        u_t0 = tangential[i] * cs_gel / (8.0 * a[i])
        decay = np.where(r <= a[i], 1.0, (2.0 / np.pi) * np.arcsin(a[i] / np.maximum(r, a[i])))
        disp[i] += decay[:, None] * u_t0[None, :]
        if grid is not None:
            rel_g = grid - centre
            r_g = np.hypot(rel_g[..., 0], rel_g[..., 1]).ravel()
            _, u_z = _radial_fields(r_g, a[i], depth[i] * share, nu, thickness, 0.0)
            depth_map[i] = u_z.reshape(sensor.depth_shape)
    out["marker_disp_m"] = disp
    out["depth_m"] = depth_map
    return out


def generate(query: Query, rng: np.random.Generator, config: SynthConfig = SynthConfig(),
             *, tags: dict | None = None) -> Episode:
    """A synthetic episode: ``simulate`` plus declared sensor noise and dropout."""
    clean = simulate(query, config)
    disp = clean["marker_disp_m"] + rng.normal(0.0, config.marker_noise_m, clean["marker_disp_m"].shape)
    force = clean["force_n"] + rng.normal(0.0, config.force_noise_n, clean["force_n"].shape)
    valid = rng.random(disp.shape[:2]) >= config.marker_dropout
    disp[~valid] = np.nan
    depth = clean["depth_m"]
    if depth is not None:
        depth = depth + rng.normal(0.0, config.depth_noise_m, depth.shape)
    return Episode(
        episode_id=query.episode_id,
        source="synthetic",
        generator=MODEL_ID,
        action_type=query.action_type,
        material=query.material,
        sensor=query.sensor,
        probe=query.probe,
        t_s=query.t_s,
        probe_pos_m=query.probe_pos_m,
        marker_disp_m=disp,
        marker_valid=valid,
        force_n=force,
        depth_m=depth,
        tags=dict(tags or {}),
    )
