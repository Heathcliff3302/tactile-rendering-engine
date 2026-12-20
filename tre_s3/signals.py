"""Clocks, observation masks and causal input construction in SI."""
import numpy as np

from .isolation import PUBLIC, TRAINING


def hold_bounds(t, z, criteria, policy):
    """Require one uninterrupted stable contact plateau. Positive z is indentation."""
    dt = np.diff(t)
    if (not np.isfinite([t, z]).all() or np.any(dt <= 0) or np.any(dt > policy.max_gap_s)):
        raise ValueError("Pose clock or coverage")
    stable = (np.abs(np.diff(z)/dt) <= criteria["velocity_mps"]) & (z[:-1] > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, stable, False]))
    spans = [(i, j) for i, j in edges.reshape(-1, 2) if t[j]-t[i] >= criteria["minimum_hold_s"]]
    if len(spans) != 1:
        raise ValueError("No unique fixed-depth hold")
    i, j = spans[0]
    if np.ptp(z[i:j+1]) > criteria["drift_m"] or np.max(z)-np.min(z[i:j+1]) > criteria["drift_m"]:
        raise ValueError("Retreat or excessive drift")
    return float(t[i]), float(t[j])


def card_values(card):
    if card is None:
        return np.empty(0)
    strength = np.asarray(card["branches_pa_m"])
    return np.array([card["equilibrium_pa_m"], strength.sum(),
                     strength @ card["tau_s"]/strength.sum()])


def observation(cfg, row, raw, rng, policy):
    t, z = raw["t"], raw["depth"]
    geo = cfg["geometry"]
    offset = cfg["design"]["positions_m"][row["family"][0]]
    start, stop = hold_bounds(t, z, cfg["criteria"], policy)
    sensors = cfg["sensors"]
    f, m = sensors["force"], sensors["points"]

    def clock(channel):
        idx = np.arange(channel["phase"], len(t), channel["stride"])
        ticks = (t[idx]-channel["offset_s"])/channel["scale"]
        mapped = ticks*channel["scale"]+channel["offset_s"]
        if np.max(abs(mapped-t[idx])) > cfg["criteria"]["solver_atol"]:
            raise ValueError("Independent clock alignment")
        return idx, ticks

    fi, ft = clock(f)
    mi, mt = clock(m)
    fz, disp = raw["fz"][fi], raw["m2"][mi]
    force = fz + rng.normal(0, f["sigma"], size=fz.shape)
    motion = disp + rng.normal(0, m["sigma"], size=disp.shape)
    force_valid = rng.random(force.shape) >= f["drop"]
    visible = rng.random(disp.shape[:2]) >= m["drop"]
    force[~force_valid] = np.nan
    motion[~visible] = np.nan
    radius = geo["radius_m"]/(1+(offset/geo["support_m"])**2)
    card = card_values(cfg["cards"].get(row["material"]))
    if card.size and cfg.get("protocol") == "transfer-v2":
        law = cfg["cards"][row["material"]]
        card = np.array([law["equilibrium_pa_m"], *law["branches_pa_m"], *law["tau_s"]])
    return dict(t=t, z=z, radius=radius, points=np.array(geo["points_m"]), offset=offset, card=card,
                ft=ft, mt=mt, fi=fi, mi=mi, force=force, motion=motion, force_valid=force_valid,
                visible=visible, fz=fz, m2=disp, start=start, stop=stop)


def inputs(obs, *, training=False):
    return {key: obs[key] for key in (PUBLIC + TRAINING if training else PUBLIC)}


def valid_motion(values, visible):
    return (values.shape == (*visible.shape, 2) and visible.dtype == bool
            and np.isfinite(values[visible]).all() and np.isnan(values[~visible]).all())


def check_output(obs, f, u):
    if (f.shape != obs["t"].shape or u.shape != (len(f), len(obs["points"]), 2)
            or not np.isfinite(f).all() or not np.isfinite(u).all() or (f < 0).any()):
        raise ValueError("Invalid prediction coverage, axis or compression sign")
    if not valid_motion(obs["motion"], obs["visible"]):
        raise ValueError("Point mask disagrees with observations")


def scale(training, cfg):
    values = []
    for obs in training:
        keep = (obs["z"][obs["fi"]] > 0) & obs["force_valid"]
        points = (obs["z"][obs["mi"]] > 0)[:, None] & obs["visible"]
        values.append([np.mean(obs["force"][keep]**2),
                       np.mean(np.sum(obs["motion"][points]**2, axis=-1))])
    rms = np.sqrt(np.mean(values, axis=0))
    if not np.isfinite(rms).all() or np.any(rms <= [cfg["sensors"][k]["sigma"] for k in ("force", "points")]):
        raise ValueError("Training signal below resolution")
    return dict(fz_n=float(rms[0]), m2_m=float(rms[1]))
