"""An axial reference and a causal relaxation basis on a prescribed depth path."""
import numpy as np


def features(time_s, depth_m, times_s):
    """Hertz coordinate and exponential memory of its increments, initially unloaded.

    For an interval with a constant input slope the state update is exact. The
    coordinate is the indentation of the contact pair, not material strain.
    """
    t, depth, tau = [np.asarray(a, dtype=float) for a in (time_s, depth_m, times_s)]
    if any(a.ndim != 1 or not np.isfinite(a).all() for a in (t,depth,tau)):
        raise ValueError("Finite vectors required")
    if (t.size != depth.size or not t.size or np.any(np.diff(t)<=0) or np.any(tau<=0)
            or np.any(np.diff(tau)<=0) or depth[0]>0):
        raise ValueError("Require unloaded start, strictly increasing time and ordered positive scales")
    x = np.maximum(depth,0.) ** 1.5
    state = np.zeros((len(t), len(tau)))
    for i in range(1,len(t)):
        if x[i] == 0:
            continue
        u = (t[i]-t[i-1])/tau
        state[i] = state[i-1]*np.exp(-u) + (x[i]-x[i-1])*(-np.expm1(-u))/u
    return np.column_stack((x,state))


def predict_force(time_s, depth_m, times_s, coefficients):
    """Predict from motion alone. No labels, optical masks or future samples."""
    design = features(time_s,depth_m,times_s)
    w = np.asarray(coefficients,float)
    if w.shape != (design.shape[1],) or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError("Nonnegative coefficients required")
    return np.maximum(design @ w,0.)


def dwell_features(time_s, depth_m, time_scale, velocity_floor):
    """Separate the hold clock from the contact clock on a single axial ramp.

    Relax while stopped and on return. Loading resets the dwell clock. This
    hypothesis does not describe repeated contacts or identify a material law.
    """
    t = np.asarray(time_s,float)
    d = np.asarray(depth_m,float)
    x = features(t,d,[])[:,0]
    if not np.isfinite([time_scale,velocity_floor]).all() or time_scale<=0 or velocity_floor<0:
        raise ValueError("Invalid dwell scale or velocity floor")
    resets = np.r_[True, np.diff(d)>velocity_floor*np.diff(t)] | (d<=0)
    last = np.maximum.accumulate(np.where(resets,np.arange(t.size),0))
    return np.column_stack((x,x*np.exp(-(t-t[last])/time_scale)))
