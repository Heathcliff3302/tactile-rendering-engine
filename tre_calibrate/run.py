"""Offline fitting, one-way holdout evaluation and label-free deployment."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.optimize import nnls, minimize_scalar

from tre_hold import Policy, compare, Unobservable
from tre_session import load_session
from .response import dwell_features, features, predict_force
from . import spectrum


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def method():
    entries = {}
    for module in ("tre_hold","tre_session","tre_calibrate"):
        folder = Path(__file__).resolve().parents[1] / module
        for f in folder.glob("*.py"):
            entries[module+"/"+f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return digest(entries)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def save_new(out, files, name, value):
    out = Path(out).resolve()
    _check(not out.is_relative_to(Path(__file__).resolve().parents[1]), "Outputs must stay outside the checkout")
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    out.mkdir(parents=True, exist_ok=False)
    for key, arrays in files.items():
        with (out/key).open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    with (out/name).open("x",encoding="utf-8") as handle:
        handle.write(encoded)


def _token(record, key):
    v = record[key]
    _check(isinstance(v,str) and v.strip() and v.strip()==v, "Nonempty trimmed identifier required")
    return v


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


HOLD_ONLY_REASON = "not evaluable: no measured pose during loading (pose_history hold_only)"
OFFSET_LIMIT_PERIODS = 1.5


def _hold_only_grid(a, start, stop):
    """Score grid for a stop-and-read hold (v0.1.3). tre_hold is unchanged.

    Window time zero stays hold_start_s, the first measured stationary pose. The force samples just outside the hold
    are valid independent readings without measured pose, so one point is inserted at hold_start_s and one at
    hold_end_s by linear interpolation between the two real force samples that straddle each time. Nothing is
    extrapolated. The paired samples inside the hold keep their readings. score_offset_s is the first paired sample
    minus hold_start_s (the interpolation span inside the hold). Offsets above 1.5 median force periods, an invalid
    straddling sample or an unpaired sample inside the hold make the hold not evaluable.
    """
    ft, f, keep, fv = a["t_s"], a["fz_n"], a["pair_valid"], a["force_valid"]
    period = float(np.median(np.diff(ft)))
    limit = OFFSET_LIMIT_PERIODS*period
    inside = (ft>=start) & (ft<=stop)
    out = dict(offset_s=None,end_offset_s=None,unevaluable=None,period_s=period)
    if not inside.any() or not keep[inside].all():
        out["unevaluable"] = "not evaluable: unpaired force inside the hold"
        return out
    first,last = np.flatnonzero(inside)[[0,-1]]
    out["offset_s"] = float(ft[first]-start)
    out["end_offset_s"] = float(stop-ft[last])
    t_new,f_new,v_new = [ft[first:last+1]],[f[first:last+1]],[np.ones(last+1-first,bool)]
    for at,outer,inner,side in ((start,first-1,first,0),(stop,last+1,last,1)):
        if ft[inner]==at:
            continue
        span = abs(ft[inner]-at)
        if outer<0 or outer>=len(ft) or not fv[outer] or span>limit:
            out["unevaluable"] = ("not evaluable: hold %s offset %.4f s exceeds %.1f force periods or lacks a "
                                  "valid straddling force sample" % ("start" if side==0 else "end",span,OFFSET_LIMIT_PERIODS))
            return out
        w = (at-ft[outer])/(ft[inner]-ft[outer])
        value = f[outer]+w*(f[inner]-f[outer])
        pos = 0 if side==0 else len(t_new)
        t_new.insert(pos,[at]); f_new.insert(pos,[value]); v_new.insert(pos,[True])
    out.update(t_s=np.concatenate(t_new).astype(float),observed_n=np.concatenate(f_new).astype(float),
               valid=np.concatenate(v_new).astype(bool))
    return out


def hold_only(plan):
    """v0.1.3 opt-in. Absent key keeps the v0.1.2 behaviour and outputs unchanged."""
    mode = plan.get("pose_history","full")
    _check(mode in ("full","hold_only"),"pose_history must be full or hold_only")
    return mode=="hold_only"


def _read_records(plan, base, split, excluded=()):
    seen, used = {}, set(excluded)
    _check({r["split"] for r in plan["records"]} == {"fit", "holdout"},
           "Assign both fitting and holdout groups before fitting")
    _check(isinstance(plan["registered_points"], bool), "Declare point registration explicitly")
    for record in plan["records"]:
        group = _token(record,"family")
        role = record["split"]
        _check(role in ("fit","holdout") and seen.setdefault(group,role)==role,"Group leakage")
    count = 0
    for record in plan["records"]:
        if record["split"]!=split:
            continue
        report, a = load_session(base/record["directory"])
        _check(report["source"]==plan["source"] and report["source"] in ("synthetic","measured"),
               "Cannot mix evidence sources")
        _check(all(report[k] is True for k in ("local_use_confirmed","independent_force","actual_pose")),
               "Unconfirmed observation source")
        observation = hashlib.sha256()
        # hold_only identifies a record by its measured pose rows; estimated motion carries no identity.
        rows = a["pose_raw_valid"] if hold_only(plan) else slice(None)
        for name in ("pose_t_s","pose_pos_m","t_s","fz_n"):
            value = a[name][rows] if name.startswith("pose_") else a[name]
            observation.update(np.ascontiguousarray(value).tobytes())
        identifiers = {digest([report["session_id"],report["program_id"]]),observation.hexdigest()}
        _check(not (identifiers & used),"Duplicate observation or identity across records")
        used.update(identifiers)
        if hold_only(plan):
            # v0.1.3: a stop-and-read rig measures pose only while stationary. Use measured rows only; estimated
            # motion never enters a design matrix.
            valid = a["pose_raw_valid"]
            t = a["pose_t_s"][valid]
            depth = report["hold"]["contact_z_m"]-a["pose_pos_m"][valid,2]
            _check(report["eligible_hold"] and t.size>1, "Unstable hold or no measured pose")
        else:
            t = a["pose_t_s"]
            depth = report["hold"]["contact_z_m"]-a["pose_pos_m"][:,2]
            _check(report["eligible_hold"] and a["pose_raw_valid"].all() and
                   np.all(a["pose_raw_segment"]==1), "Unstable hold or incomplete pose history")
        _check(depth[0]<=0 and depth[-1]<=0 and np.any(depth>0),"Need complete unloaded-to-unloaded press")
        _check(np.count_nonzero(np.diff((depth>0).astype(int))==1)==1,"Expected a single press")
        count += 1
        yield record, report, a, sorted(identifiers), t, depth
    _check(count>0,"No records in requested split")


def _sample(t, design, times):
    return np.column_stack([np.interp(times,t,column,left=np.nan,right=np.nan) for column in design.T])


def _points(a, t, design):
    if "point_id" not in a:
        return
    use = a["point_pair_valid"]
    for key in np.unique(a["point_id"][use]):
        mask = use & (a["point_id"]==key)
        # A reference reset invalidates a shared displacement origin for this point.
        if len(np.unique(a["reference_id"][mask])) != 1:
            continue
        x = _sample(t,design,a["point_t_s"][mask])
        if np.isfinite(x).all():
            yield str(key),x,a["point_disp_m"][mask],mask


def _fit_dwell(presses, times):
    """Profile one effective time constant using only registered fitting presses."""
    def solve(tau):
        designs,targets = [],[]
        for t,d,a,start,stop,floor in presses:
            # Weight complete programs equally irrespective of logging rate.
            raw = dwell_features(t,d,tau,floor)
            mask = a["pair_valid"] & (a["t_s"]>=start) & (a["t_s"]<=stop)
            weight = np.sqrt(mask.sum())
            _check(weight>0, "Missing supported hold samples")
            designs.append(_sample(t,raw,a["t_s"][mask])/weight)
            targets.append(a["fz_n"][mask]/weight)
        x = np.vstack(designs)
        _check(np.linalg.matrix_rank(x)==2, "No resolvable dwell contrast")
        return nnls(x,np.concatenate(targets))
    tau = times[0]
    if len(times)>1:
        result = minimize_scalar(lambda s: solve(np.exp(s))[1],bounds=np.log([times[0],times[-1]]),
                                 method="bounded")
        _check(result.success, "Dwell fit failed")
        tau = float(np.exp(result.x))
    w,residual = solve(tau)
    return dict(scale_s=tau,weights=w.tolist(),fit_residual_n=float(residual),
                at_bound=bool(len(times)>1 and np.any(np.isclose(tau,[times[0],times[-1]]))),
                scale_fixed=len(times)==1,active=bool(w[1]>0))


def fit(path, out):
    """Fit only training recordings; do not open holdout observations."""
    path = Path(path)
    cfg = _load(path)
    _check(cfg["schema"]=="tre-calibration/1","Calibration plan version")
    policy = Policy.read(path.parent/cfg["policy"])
    times = cfg["times_s"]
    _check(isinstance(times,list) and len(times)>0, "Missing relaxation scales")
    xx, yy, sessions, points = [],[],[],{}
    presses = []
    registered = cfg["registered_points"] is True
    partial = hold_only(cfg)
    if partial:
        _check(not registered and "spectrum" not in cfg,
               "hold_only plans cannot register points or request the loading-history spectrum")
    for row,r,a,ids,t,d in _read_records(cfg,path.parent,"fit"):
        presses.append((t,d,a,r["hold_start_s"],r["hold_end_s"],r["hold"]["velocity_mps"]))
        x = features(t,d,times)
        force = _sample(t,x,a["t_s"])
        use = a["pair_valid"] & (force[:,0]>0)
        if partial:
            use &= (a["t_s"]>=r["hold_start_s"]) & (a["t_s"]<=r["hold_end_s"])
        _check(use.any(),"No force in contact")
        weight = np.sqrt(use.sum())
        xx.append(force[use]/weight)
        yy.append(a["fz_n"][use]/weight)
        sessions.append(dict(group=row["family"], ids=ids, report=r["report_sha256"],
                             depth_m=float(d.max()),session=r["session_id"]))
        if registered:
            for key,px,py,_ in _points(a,t,x):
                points.setdefault(key,[]).append((px/np.sqrt(len(px)),py/np.sqrt(len(px))))
    x,y = np.vstack(xx),np.concatenate(yy)
    if partial:
        coeff = None
    else:
        _check(np.linalg.matrix_rank(x)==x.shape[1], "Unidentifiable relaxation basis")
        coeff = nnls(x,y)[0]
    base = nnls(x[:,:1],y)[0]
    _check(base[0]>0,"No positive compressive response")
    field = {}
    for key, rows in points.items():
        px,py = [np.vstack(z) for z in zip(*rows)]
        if np.linalg.matrix_rank(px)==px.shape[1]:
            field[key] = dict(static=np.linalg.lstsq(px[:,:1],py,rcond=None)[0].tolist(),
                              memory=np.linalg.lstsq(px,py,rcond=None)[0].tolist())
    floor = presses[0][-1]
    _check(all(p[-1]==floor for p in presses),"Use one velocity floor for the study")
    modes = spectrum.fit_spectrum(presses,cfg["spectrum"]) if "spectrum" in cfg else None
    if modes and registered:
        mode_points = {}
        for t,d,a,*_ in presses:
            design = spectrum.basis(t,d,modes["radius_m"],modes["taus"])
            for key,px,py,_ in _points(a,t,design):
                if key in field:
                    mode_points.setdefault(key,[]).append((px/np.sqrt(len(px)),py/np.sqrt(len(px))))
        for key,rows in mode_points.items():
            px,py = [np.vstack(z) for z in zip(*rows)]
            if np.linalg.matrix_rank(px)==px.shape[1]:
                field[key]["spectrum"] = np.linalg.lstsq(px,py,rcond=None)[0].tolist()
    model = dict(schema="tre-local-response/1",source=cfg["source"],setup=_token(cfg,"setup"),
                 spectrum=modes,
                 dwell=_fit_dwell(presses,times),velocity_floor_mps=floor,
                 method=method(),plan=digest(cfg),policy=asdict(policy),fit=sessions,
                 times_s=times,static=base.tolist(),memory=None if partial else coeff.tolist(),
                 condition=float(np.linalg.cond(x[:,:1] if partial else x)),points=field,
                 scope="local axial diagnostic only",units="depth m, force N, time s")
    if partial:
        model.update(pose_history="hold_only",
                     unevaluable={"memory":HOLD_ONLY_REASON,"spectrum":HOLD_ONLY_REASON},
                     static_scope="hold samples only")
    model["digest"] = digest(model)
    save_new(out,{},"model.json",model)
    return dict(kind="local_fit",source=model["source"],records=len(sessions),
                point_models=len(field),condition=model["condition"],digest=model["digest"])


def load_model(path):
    model = _load(path)
    _check(model["schema"]=="tre-local-response/1" and model["method"]==method(),"Wrong source revision")
    _check(model["digest"]==digest({k:v for k,v in model.items() if k!="digest"}),"Changed model")
    return model


def _point_metrics(a,t,x,field,trace,mode_design):
    err = {"static":[],"memory":[]}
    if mode_design is not None:
        err["spectrum"] = []
    total = int(a["point_pair_valid"].sum()) if "point_pair_valid" in a else 0
    if "point_id" in a:
        for key in ("point_id","point_t_s","point_disp_m","reference_id","point_pair_valid"):
            trace[key] = a[key]
        for method_name in err:
            trace[method_name+"_m"] = np.full(a["point_disp_m"].shape,np.nan)
    for key,px,py,mask in _points(a,t,x):
        if key not in field:
            continue
        methods = {"static":px[:,:1],"memory":px}
        if mode_design is not None and "spectrum" in field[key]:
            methods["spectrum"] = _sample(t,mode_design,a["point_t_s"][mask])
        for name,inputs in methods.items():
            pred = inputs@np.asarray(field[key][name])
            trace[name+"_m"][mask] = pred
            err[name].extend(np.sum((pred-py)**2,axis=1))
    return dict(paired=total,scored=len(err["memory"]),
                by_method={k:len(v) for k,v in err.items()},
                p95_m={k:float(np.percentile(np.sqrt(v),95)) if v else None for k,v in err.items()},
                rmse_m={k:float(np.sqrt(np.mean(v))) if v else None for k,v in err.items()})


def _force_metrics(r,a,p,matched):
    times = a["t_s"]
    start,stop = r["hold_start_s"],r["hold_end_s"]
    phases = dict(loading=times<start,holding=(times>=start)&(times<=stop),release=times>stop)
    obs = a["fz_n"]
    depth = r["hold"]["contact_z_m"]-a["pos_m"][:,2]
    err = p-obs
    bins = {}
    for key,phase in phases.items():
        use = phase & matched
        bins[key] = dict(samples=int(use.sum()),
                         rmse_n=float(np.sqrt(np.mean(err[use]**2))) if use.any() else None)
    # Only integrate adjacent paired samples. Never fill a gap in the force loop.
    ok = matched[1:] & matched[:-1] & (np.diff(times)<=r["max_gap_s"]["force"])
    def work(f):
        return float(((f[1:]+f[:-1])/2)[ok] @ np.diff(depth)[ok]) if ok.any() else None
    return dict(phases=bins,contact_rmse_n=float(np.sqrt(np.mean(err[matched]**2))),
                p95_abs_n=float(np.percentile(np.abs(err[matched]),95)),
                peak_error_n=float(np.max(p[matched])-np.max(obs[matched])),
                observed_work_j=work(obs),predicted_work_j=work(p),work_segments=int(ok.sum()))


def assess(path, model_path, out):
    path = Path(path)
    cfg, model = _load(path),load_model(model_path)
    _check(digest(cfg)==model["plan"] and model["source"]==cfg["source"],"Changed registration plan")
    policy = Policy(**model["policy"])
    _check(policy==Policy.read(path.parent/cfg["policy"]),"Policy changed")
    excluded = [v for record in model["fit"] for v in record["ids"]]
    reports,files = [],{}
    for row,r,a,ids,t,d in _read_records(cfg,path.parent,"holdout",excluded):
        begin = perf_counter_ns()
        x = features(t,d,model["times_s"])
        target = a["t_s"]
        keep = a["pair_valid"]
        observed = a["fz_n"]
        score = {}
        predicted = {}
        curves = {}
        partial = model.get("pose_history")=="hold_only"
        for name,design in (("static",x[:,:1]),("memory",x)):
            if model[name] is None:
                continue
            curves[name] = np.maximum(design@model[name],0)
            predicted[name] = np.interp(target,t,curves[name],left=np.nan,right=np.nan)
        _check(model["velocity_floor_mps"] == r["hold"]["velocity_mps"], "Velocity criterion changed")
        dwell = dwell_features(t,d,model["dwell"]["scale_s"],model["velocity_floor_mps"])
        curves["dwell"] = dwell @ model["dwell"]["weights"]
        predicted["dwell"] = np.interp(target,t,curves["dwell"],left=np.nan,right=np.nan)
        modes,mode_design = model["spectrum"],None
        if modes:
            mode_design = spectrum.basis(t,d,modes["radius_m"],modes["taus"])
            curves["spectrum"] = spectrum.predict(mode_design,modes)
            predicted["spectrum"] = np.interp(target,t,curves["spectrum"],left=np.nan,right=np.nan)
        elapsed = (perf_counter_ns()-begin)/1e6
        matched = keep & (a["pos_m"][:,2]<r["hold"]["contact_z_m"])
        _check(matched.any(),"No paired contact")
        start,stop = r["hold_start_s"],r["hold_end_s"]
        scoring = None
        if partial:
            scoring = _hold_only_grid(a,start,stop)
        for name,p in predicted.items():
            try:
                if scoring is None:
                    hold = compare(target,observed,p,start,stop,policy,keep)
                elif scoring["unevaluable"]:
                    raise Unobservable(scoring["unevaluable"])
                else:
                    # Prediction on the inserted grid comes from the pose grid; hold_start_s and hold_end_s are
                    # measured pose times, so it is defined there without extrapolation.
                    pg = np.interp(scoring["t_s"],t,curves[name],left=np.nan,right=np.nan)
                    hold = compare(scoring["t_s"],scoring["observed_n"],pg,start,stop,policy,scoring["valid"])
            except Unobservable as exc:
                hold = {"passed":False,"unobservable":str(exc)}
            score[name] = dict(hold=hold,**_force_metrics(r,a,p,matched))
        file = f"trace-{len(reports)}.npz"
        files[file] = dict(t_s=target,valid=keep,observed_n=observed,static_n=predicted["static"],dwell_n=predicted["dwell"],
                           memory_n=predicted["memory"] if "memory" in predicted else np.full(target.shape,np.nan),
                           pose_t_s=t,depth_m=d,hold_start_s=r["hold_start_s"],hold_end_s=r["hold_end_s"])
        if modes:
            files[file]["spectrum_n"] = predicted["spectrum"]
        m2 = (_point_metrics(a,t,x,model["points"],files[file],mode_design) if not partial else
              dict(paired=0,scored=0,by_method={},p95_m={},rmse_m={},unevaluable=HOLD_ONLY_REASON))
        record = dict(family=row["family"],session=r["session_id"],program=r["program_id"],
                      block=row.get("block","holdout"),coverage=r["coverage"],warnings=r["warnings"],
                      input_digest=r["report_sha256"],trace=file,force=score,points=m2,
                      unseen_session=all(rec["session"]!=r["session_id"] for rec in model["fit"]),
                      max_depth_m=float(d.max()),force_replay_ms=elapsed)
        if partial:
            record["unevaluable"] = model["unevaluable"]
            record["score_interval_s"] = [start,stop]
            record["score_offset_s"] = scoring["offset_s"]
            record["score_end_offset_s"] = scoring["end_offset_s"]
            if scoring["unevaluable"]:
                record["hold_unevaluable"] = scoring["unevaluable"]
        reports.append(record)
    summary = dict(schema="tre-local-assessment/1",source=model["source"],setup=model["setup"],
                   model_digest=model["digest"],policy=asdict(policy),records=reports,
                   scope="local hold diagnostics only; no transfer or milestone decision")
    summary["digest"] = digest(summary)
    save_new(out,files,"assessment.json",summary)
    return dict(kind="diagnostic",source=model["source"],programs=len(reports),
                memory_hold_in_budget=(sum(v["force"]["memory"]["hold"]["passed"] for v in reports)
                                       if model["memory"] is not None else None),
                dwell_hold_in_budget=sum(v["force"]["dwell"]["hold"]["passed"] for v in reports),
                point_coverage=sum(v["points"]["scored"] for v in reports),digest=summary["digest"])


def replay(model_path, motion, out):
    model = load_model(model_path)
    with np.load(motion,allow_pickle=False) as z:
        _check(set(z.files)=={"t_s","depth_m","setup"} and z["setup"].item()==model["setup"],
               "Require motion-only input and matching setup")
        t,d = z["t_s"],z["depth_m"]
    _check(d.size and d.max()<=max(r["depth_m"] for r in model["fit"]),"Depth beyond calibration envelope")
    f = predict_force(t,d,model["times_s"],model["memory"]) if model["memory"] is not None else None
    _check(np.count_nonzero(np.diff((d>0).astype(int))==1)<=1,"Repeated press outside calibration scope")
    info = dict(schema="tre-motion-replay/1",model_digest=model["digest"],source=model["source"],
                samples=len(t),scope="local prediction only")
    dwell = dwell_features(t,d,model["dwell"]["scale_s"],model["velocity_floor_mps"])
    result = dict(t_s=t,fz_n=f,dwell_n=dwell @ model["dwell"]["weights"])
    if f is None:
        del result["fz_n"]
        info["unevaluable"] = model["unevaluable"]
    modes = model["spectrum"]
    if modes:
        design = spectrum.basis(t,d,modes["radius_m"],modes["taus"])
        result["spectrum_n"] = spectrum.predict(design,modes)
    save_new(out,{"prediction.npz":result},"replay.json",info)
    return info
