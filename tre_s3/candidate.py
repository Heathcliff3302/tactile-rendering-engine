"""Self-contained causal estimators. No evaluator, hold policy or data-path imports."""
from io import BytesIO
import json
import sys
import time

import numpy as np

QUERY = {"t", "z", "offset", "radius", "points", "card"}
OBS = {"fi", "force", "mi", "motion", "visible"}


def memory(t, x, tau):
    # Exact response to the piecewise linear aggregate loading history.
    dt = np.diff(t)/tau
    a = np.exp(-dt)
    drive = -np.expm1(-dt)/dt * np.diff(x)
    out = np.empty_like(x)
    out[0] = x[0]
    for j, (factor, inc) in enumerate(zip(a, drive)):
        out[j+1] = factor*out[j]+inc
    return out


def features(q, fit, method, taus):
    t, d = q["t"], np.maximum(0, q["z"])
    if t.shape != d.shape or not np.all(np.diff(t) > 0):
        raise ValueError("Expected an increasing pose clock")
    # Local elastic volume from the public parabolic contact geometry.
    volume = np.pi*float(q["radius"])*d**2
    base = np.sqrt(float(q["radius"]))*d**1.5 if method == "B1" else volume
    force = np.column_stack([base] + [memory(t, base, tau) for tau in taus])
    # A single smoothed source, independent of the evaluator's spatial representation.
    r = q["points"] - [float(q["offset"]), 0.]
    width = fit["width_m"]
    radial = r/width * np.exp(-np.sum(r*r, axis=1, keepdims=True)/(2*width**2))
    field = volume[:, None, None] * radial / (2*np.pi*width**2)
    return force, field


def fit_spectrum(data, settings, initial, optimizer):
    """Variable projection on noisy loading and hold forces of rigid training ramps.

    Trial poles are optimized in log seconds. At each trial, eliminate the elastic
    scale first, then fit the two bounded, nonnegative memory gains. Only the
    aggregate indentation volume is used. There are no per-cell observations.
    """
    cfg = settings["transfer"]
    limits = np.asarray(cfg["tau_bounds_s"], float)
    if limits.shape != (2, 2) or np.any(limits <= 0) or limits[0,0] <= limits[1,1]:
        raise ValueError("Need disjoint slow and fast search intervals")
    length = max(len(q["t"]) for q in data)
    volume = np.zeros((length, len(data)))
    observed = np.full_like(volume, np.nan)
    dt = float(np.diff(data[0]["t"])[0])
    for j, q in enumerate(data):
        if q["card"].size or not np.allclose(np.diff(q["t"]), dt):
            raise ValueError("Spectrum fitting requires uniformly sampled rigid training ramps")
        d = q["z"]
        volume[:len(d), j] = np.maximum(0., d)**2 * np.pi*float(q["radius"])
        i = q["fi"]
        valid = (d[i] > 0) & (np.diff(d, prepend=d[0])[i] >= 0)
        observed[i[valid], j] = q["force"][valid]
    keep = np.isfinite(observed)
    y, v = observed[keep], volume[keep]
    if not v.size or v @ v <= 0:
        raise ValueError("No elastic signal")
    k = (v @ y)/(v @ v)
    dv = np.diff(volume, axis=0)

    def evaluate(log_t):
        decay = np.exp(-dt/np.exp(log_t))
        step = -np.expm1(-dt/np.exp(log_t))*np.exp(log_t)/dt
        q = np.empty((*volume.shape, len(log_t)))
        q[0] = volume[0, :, None]
        for i, delta in enumerate(dv):
            q[i+1] = decay*q[i]+step*delta[:, None]
        memory_basis = q[keep]
        projection = (v @ memory_basis)/(v @ v)
        g, _, rank, _ = np.linalg.lstsq(memory_basis-np.outer(v, projection), y-v*k, rcond=None)
        if rank != len(log_t):
            raise ValueError("Indistinguishable response modes")
        g = np.maximum(g, 0.)
        cap = settings["cap_fraction"]
        if g.sum() > cap*(k-projection @ g):
            g *= cap*k/(g.sum()+cap*(projection @ g))
        static = k-projection @ g
        return v*static+memory_basis @ g-y, [float(static), *g.tolist()]

    eps = cfg["tolerance"]
    fit = optimizer(lambda z: evaluate(z)[0], np.log(initial), bounds=np.log(limits.T),
                    max_nfev=cfg["max_iterations"], ftol=eps, gtol=eps, xtol=eps)
    if not fit.success:
        raise ValueError("Training-only spectrum optimization did not converge")
    residual, weights = evaluate(fit.x)
    return dict(taus=np.exp(fit.x).tolist(), weights=weights, at_bound=fit.active_mask.tolist(),
                training_rms_n=float(np.sqrt(np.mean(residual**2))), evaluations=int(fit.nfev))


def series_response(t, volume, model, card):
    """Diagonalize the passive aggregate series system, with one state per branch.

    The states are dashpot volumes scaled by sqrt(gain * time constant).
    Eliminating the two elastic volumes at equal force leaves a symmetric
    diagonal-minus-rank-one relaxation matrix. Integrate its causal modes.
    """
    finger = np.asarray(model["weights"])
    obj = np.asarray(card)
    n = len(finger)-1
    gains = np.r_[finger[1:], obj[1:3]]
    tau = np.r_[model["taus"], obj[3:]]
    if np.any(tau <= 0) or np.any(gains < 0) or min(finger[0], obj[0]) <= 0:
        raise ValueError("Expected a passive series system")
    kf, ko = finger.sum(), obj[:3].sum()
    total = kf+ko
    root = np.sqrt(gains/tau)
    signed = root.copy()
    signed[n:] *= -1
    drive = root * np.r_[np.full(n, ko/total), np.full(len(gains)-n, kf/total)]
    poles, modes = np.linalg.eigh(np.diag(1/tau)-np.outer(signed, signed)/total)
    if np.any(poles <= 0):
        raise ValueError("Nonpositive decay rate")
    projected = modes.T @ drive
    deficits = np.column_stack([volume-memory(t, volume, 1/p) for p in poles])
    state = deficits * (projected/poles)
    force = volume*(kf*ko/total) - state @ projected
    compressed = (ko*volume + state @ (modes.T @ signed))/total
    return force, compressed, state


def train(data, settings, method, taus, optimizer=None):
    if method == "B0":
        return dict(method=method, taus=taus, weights=[], gain=0.)
    x, y, xy, xx = [], [], 0., 0.
    for q in data:
        f, u = features(q, settings, method, taus)
        i = q["fi"]
        z = q["z"]
        use = (z[i] > 0) & np.isfinite(q["force"]) & (np.diff(z, prepend=z[0])[i] >= 0)
        x.append(f[i][use])
        y.append(q["force"][use])
        valid = q["visible"]
        a = u[q["mi"]][valid].ravel()
        b = q["motion"][valid].ravel()
        xy += a @ b
        xx += a @ a
    x, y = np.vstack(x), np.concatenate(y)
    # Eliminate the elastic column first, then regress rate and causal memory.
    static = x[:, 0]
    scale = static @ static
    k = static @ y / scale
    w = [k]
    if taus:
        proj = (static @ x[:, 1:])/scale
        design = x[:, 1:] - np.outer(static, proj)
        dyn = np.maximum(np.linalg.lstsq(design, y-k*static, rcond=None)[0], 0.)
        w = [k-proj @ dyn, *dyn]
    if w[0] <= 0 or xx <= 0 or not np.isfinite(w).all():
        raise ValueError("Unidentifiable training response")
    result = dict(method=method, taus=taus, weights=list(map(float, w)), gain=float(xy/xx))
    if method == "R" and "transfer" in settings:
        result.update(fit_spectrum(data, settings, taus, optimizer))
    return result


def predict(q, settings, model):
    method = model["method"]
    f, u = features(q, settings, method, model["taus"])
    if method == "B0":
        return np.zeros(len(f)), np.zeros_like(u), f
    weights = model["weights"]
    elastic = f[:, 0] * weights[0]
    force = elastic.copy()
    if len(weights) > 1:
        force += f[:, 1]*weights[1]
    if method == "R":
        limit = settings["cap_fraction"]*elastic
        force += np.clip(f[:, 2]*weights[2], -limit, limit)
    state = [f]
    if q["card"].size and "transfer" in settings and method in {"P","R"}:
        if q["card"].size != 5:
            raise ValueError("Missing prior object branch descriptions")
        force, volume, modes = series_response(q["t"], f[:, 0], model, q["card"])
        share = np.divide(volume, f[:, 0], out=np.zeros_like(volume), where=f[:, 0]>0)
        u *= np.clip(share, 0., 1.)[:, None, None]
        state.append(modes)
    elif q["card"].size:
        # First-moment approximation from independent material descriptors.
        stiffness, strength, tau = q["card"][:3]
        volume = np.pi*float(q["radius"])*np.maximum(q["z"], 0.)**2
        k = np.divide(elastic, volume, out=np.zeros_like(volume), where=volume>0)
        share = stiffness/(k+stiffness)
        correction = np.zeros_like(volume)
        if method in {"P", "R"} and strength:
            response = memory(q["t"], volume, tau)
            correction = strength*response*(1-share)**2
            state.append(response[:, None])
        force = elastic*share + (force-elastic)*share**2 + correction
        u *= share[:, None, None]
    return np.where(q["z"] > 0, np.maximum(0., force), 0.), u*model["gain"], np.column_stack(state)


def execute(request, data, optimizer=None):
    action, settings = request["action"], request["fit"]
    if action == "train":
        model = train(data, settings, request["method"], request["taus"], optimizer)
        return {"model": np.array(json.dumps(model, allow_nan=False))}
    model, out, timings = request["model"], {}, []
    for i, q in enumerate(data):
        t0 = time.perf_counter_ns()
        f, u, state = predict(q, settings, model)
        timings.append((time.perf_counter_ns()-t0)/len(f))
        out[f"f{i}"], out[f"u{i}"] = f, u
        if action == "probe":
            out[f"s{i}"] = state
    out["ns"] = np.array(timings)
    return out


def worker():
    # Resolve NumPy's lazy ZIP and codec imports before closing file access.
    warm = BytesIO()
    np.savez(warm, value=np.zeros(1))
    warm.seek(0)
    with np.load(warm, allow_pickle=False) as f:
        _ = f["value"]
    # All numeric data is exchanged on anonymous pipes. Deny further filesystem
    # opens after imports. This guard checks accidental reads, not hostile code.
    def guard(event, args):
        if event == "open" or event.startswith(("socket.", "subprocess.", "os.listdir", "os.scandir")):
            raise PermissionError("Worker cannot access files or external services")
    request = json.loads(sys.stdin.buffer.readline())
    optimizer = None
    if request.get("method") == "R" and "transfer" in request["fit"]:
        from scipy.optimize import least_squares
        optimizer = least_squares
    sys.addaudithook(guard)
    if request["action"] == "guard":
        open(request["probe"], "rb")
        raise AssertionError("Unexpected file access")
    if request["action"] not in {"train", "predict", "probe"}:
        raise ValueError("Unknown worker action")
    fields = QUERY | OBS if request["action"] == "train" else QUERY
    with np.load(BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as arrays:
        idx = range(request["count"])
        if set(arrays.files) != {f"{i}_{k}" for i in idx for k in fields}:
            raise ValueError("Unexpected input or missing channels")
        data = [{k: arrays[f"{i}_{k}"] for k in fields} for i in idx]
    buf = BytesIO()
    np.savez(buf, **execute(request, data, optimizer))
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    worker()
