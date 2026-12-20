"""Private evaluator. Independent annular cells with two bodies in series."""
import math
import numpy as np


def coefficients(body, dt):
    """Exact exponential branch update for linear strain within each implicit step."""
    tau = np.asarray(body["tau_s"], float)
    k = np.asarray(body["branches_pa_m"], float)
    kinf = body["equilibrium_pa_m"]
    if (tau.shape != (2,) or k.shape != tau.shape or np.any(tau <= 0)
            or kinf <= 0 or np.any(k < 0) or not np.isfinite([tau, k]).all()):
        raise ValueError("Invalid viscoelastic law")
    decay = np.exp(-dt / tau)
    beta = k * (-np.expm1(-dt / tau)) * tau / dt
    return decay[:, None], beta[:, None], kinf + beta.sum()


def integrate(x, dt, finger, obj):
    """Return cell pressure, finger displacement and worst internal force imbalance.

    x is a time by cell array of positive indentation in metres. For each body,
    pressure_new = effective_stiffness * x_new + history. Solve both new strains
    together, then update both histories. Each experiment starts from rest.
    """
    a, b, k = coefficients(finger, dt)
    xf = np.zeros(x.shape[1])
    qf = np.zeros((2, xf.size))
    if obj is not None:
        c, d, h = coefficients(obj, dt)
        xo, qo = xf.copy(), qf.copy()
    pressure, disp = np.empty_like(x, dtype=float), np.empty_like(x, dtype=float)
    imbalance = 0.
    for i, total in enumerate(x):
        # Initialise an instantaneous step with its unrelaxed modulus.
        if i == 0:
            b0 = np.array(finger["branches_pa_m"])[:, None]
            k0 = finger["equilibrium_pa_m"] + b0.sum()
        else:
            b0, k0 = b, k
        hist_f = a*qf - b0*xf
        shift = hist_f[0] + hist_f[1]
        if obj is None:
            xf = total
        else:
            if i == 0:
                d0 = np.array(obj["branches_pa_m"])[:, None]
                h0 = obj["equilibrium_pa_m"] + d0.sum()
            else:
                d0, h0 = d, h
            hist_o = c*qo - d0*xo
            xf = (h0*total + hist_o[0] + hist_o[1] - shift) / (k0+h0)
            xo = total - xf
            qo = hist_o + d0*xo
        qf = hist_f + b0*xf
        trial = k0*xf + shift
        if obj is not None:
            other = obj["equilibrium_pa_m"] * xo + qo[0] + qo[1]
            imbalance = max(imbalance, float(np.max(np.abs(other-trial))))
        # Unilateral projection on the return stroke. No repeated contact in this protocol.
        live = (total > 0) & (trial > 0)
        pressure[i] = np.where(live, trial, 0)
        disp[i] = np.where(live, xf, 0)
    return pressure, disp, imbalance


def influence(r, offset, points, settings):
    angle = np.arange(settings["rays"]) * (2*math.pi / settings["rays"])
    cells = r[:, None, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    shift = points[None, None, :, :] - cells[:, :, None, :] - [offset, 0.]
    width = settings["kernel_m"]
    weight = np.exp(-np.sum(shift**2, axis=-1)/(2*width**2)) / (2*math.pi*width**2)
    return (settings["gain"] / width * (shift*weight[..., None]).mean(axis=1)).reshape(len(r), -1)


def trajectory(cfg, family, hold, refinement):
    p, d, v = family
    design, settings = cfg["design"], cfg["solver"]
    depth = design["depths_m"][d]
    speed = design["speeds_mps"][v]
    dt = settings["tick_s"]/refinement
    start = settings["approach_s"] + depth/speed
    end = start + hold
    t = np.arange(round((end + depth/speed + settings["approach_s"])/dt)+1)*dt
    z = np.minimum(np.minimum(t-settings["approach_s"], end+depth/speed-t)*speed, depth)
    return t, z, design["positions_m"][p]


def solve(cfg, family, hold, material, *, refinement=1):
    settings, surface = cfg["solver"], cfg["geometry"]
    subdivisions = settings["substeps"] * refinement
    t, z, offset = trajectory(cfg, family, hold, subdivisions)
    radius = surface["radius_m"] / (1 + (offset / surface["support_m"])**2)
    n = settings["rings"]*refinement
    dh = surface["limit_m"] / n
    if np.max(z) > surface["limit_m"]:
        raise ValueError("Indentation outside synthetic surface")
    height = (np.arange(n) + .5)*dh
    area = 2*math.pi*radius*dh
    x = np.maximum(0., z[:, None] - height)
    pressure, xf, imbalance = integrate(x, t[1]-t[0], cfg["finger"], material)
    kernel = influence(np.sqrt(2*radius*height), offset, np.array(surface["points_m"]), settings)
    take = slice(None, None, subdivisions)
    fz = area * pressure[take].sum(axis=1)
    m2 = (area * xf[take] @ kernel).reshape(len(fz), -1, 2)
    return dict(t=t[take], depth=z[take], fz=fz, m2=m2, imbalance_n=imbalance*area*n)
