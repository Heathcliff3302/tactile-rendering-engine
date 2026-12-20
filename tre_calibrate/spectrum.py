"""Local rigid-reference counterpart of the two-mode synthetic response.

The sensor has no access to the simulator's latent scales. Regress one static
and two bounded relaxation gains against independent load on the actual
pose clock. Linear interpolation occurs after integrating motion.
"""
import numpy as np
from scipy.optimize import least_squares, nnls


def basis(t, depth, radius, scales):
    volume = np.pi * radius * np.maximum(depth, 0.)**2
    dt = np.diff(t)[:, None] / np.asarray(scales)
    decay = np.exp(-dt)
    drive = -np.expm1(-dt) / dt * np.diff(volume)[:, None]
    state = np.zeros((volume.size, 2))
    for i in range(len(dt)):
        state[i+1] = decay[i] * state[i] + drive[i]
    return np.column_stack((volume, state))


def predict(design, model):
    gains = model["weights"]
    elastic = design[:, 0] * gains[0]
    limit = elastic * model["cap_fraction"]
    force = elastic + design[:, 1] * gains[1] + np.clip(design[:, 2] * gains[2], -limit, limit)
    return np.where(elastic > 0, np.maximum(force, 0.), 0.)


def fit_spectrum(presses, spec):
    """Variable projection on the loading and hold phases. Programs have equal weight."""
    radius, cap = spec["radius_m"], spec["cap_fraction"]
    bounds = np.asarray(spec["tau_bounds_s"], float)
    initial = np.asarray(spec["initial_s"], float)
    if (bounds.shape != (2, 2) or initial.shape != (2,) or
            not np.isfinite([radius, cap]).all() or min(radius, cap) <= 0 or
            not np.isfinite(bounds).all() or np.any(bounds <= 0) or
            bounds[0, 0] <= bounds[1, 1] or not np.all((bounds[:, 0] < initial) & (initial < bounds[:, 1]))):
        raise ValueError("Specify positive geometry and separated slow and fast intervals")
    data, targets = [], []
    for t, d, arrays, _, stop, _ in presses:
        times = arrays["t_s"]
        use = arrays["pair_valid"] & (times <= stop) & (np.interp(times, t, d) > 0)
        if not use.any():
            raise ValueError("No supported training ramp")
        scale = np.sqrt(use.sum())
        data.append((t, d, times[use], scale))
        targets.append(arrays["fz_n"][use]/scale)
    y = np.concatenate(targets)

    def solve(log_tau):
        tau = np.exp(log_tau)
        matrices = []
        for t, d, times, scale in data:
            x = basis(t, d, radius, tau)
            matrices.append(np.column_stack([np.interp(times, t, col) for col in x.T])/scale)
        x = np.vstack(matrices)
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError("Indistinguishable response modes")
        # Reparameterize the nonnegative cone g_slow + g_fast <= cap * k_static.
        transform = np.eye(3)
        transform[0, 1:] = 1/cap
        design = x @ transform
        norm = np.linalg.norm(design, axis=0)
        w = transform @ (nnls(design/norm, y)[0]/norm)
        return x @ w - y, w, float(np.linalg.cond(design/norm))

    result = least_squares(lambda z: solve(z)[0], np.log(initial), bounds=np.log(bounds.T))
    if not result.success:
        raise ValueError("Relaxation fit did not converge")
    err, w, condition = solve(result.x)
    if w[0] <= 0:
        raise ValueError("No positive compressive scale")
    return dict(radius_m=radius, cap_fraction=cap, weights=w.tolist(),
                taus=np.exp(result.x).tolist(), at_bound=result.active_mask.tolist(),
                inactive=(w[1:] == 0).tolist(), capped=bool(np.isclose(w[1:].sum(), cap*w[0])),
                condition=condition, jacobian_rank=int(np.linalg.matrix_rank(result.jac)),
                training_rms_n=float(np.linalg.norm(err)/np.sqrt(len(data))))
