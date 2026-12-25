"""Dimensionless calibration identities. Nothing here configures an instrument."""
import json

import numpy as np
import pytest

from tre_calibrate import run
from tre_calibrate.response import dwell_features


def write(path, obj):
    path.write_text(json.dumps(obj),encoding="utf-8")


@pytest.fixture
def study(tmp_path, monkeypatch):
    cfg = dict(schema="tre-calibration/1",source="synthetic",setup="test",times_s=[1],
               registered_points=True,policy="policy.json",
               records=[dict(directory="train",family="train",split="fit"),
                        dict(directory="reserved",family="test",split="holdout")])
    policy = dict(windows=[[i,i+1] for i in range(4)],min_difference_n=1,max_gap_s=1,
                  signal_floor_n=1,version="unit")
    write(tmp_path/"policy.json",policy)
    path = tmp_path/"plan.json"
    write(path,cfg)
    opened = []

    def load(folder):
        opened.append(folder.name)
        report = dict(source="synthetic",session_id=folder.name,program_id="unit",
                      independent_force=True,actual_pose=True,local_use_confirmed=True,
                      hold=dict(contact_z_m=0,velocity_mps=0),eligible_hold=True,
                      hold_start_s=1,hold_end_s=5,report_sha256="test",
                      max_gap_s=dict(force=1),warnings=[],coverage={})
        t = np.arange(7.)
        d = ((t>0)&(t<6)).astype(float) * (1 if folder.name=="train" else 0.5)
        good = np.ones_like(t,dtype=bool)
        pos = np.column_stack((t*0,t*0,-d))
        p = np.column_stack((d,-d))
        a = dict(pose_t_s=t,t_s=t,pose_pos_m=pos,pos_m=pos,pose_raw_valid=good,
                 pose_raw_segment=good.astype(int),pair_valid=good,fz_n=dwell_features(t,d,1,0)@[1,1],
                 point_id=t*0,point_t_s=t,point_pair_valid=good,reference_id=t*0,point_disp_m=p)
        return report,a
    monkeypatch.setattr(run,"load_session",load)
    return path,cfg,opened


def test_offline_blind_and_motion_only(study,tmp_path):
    path,cfg,opened = study
    model = tmp_path/"fit"/"model.json"
    run.fit(path,model.parent)
    assert opened==["train"]
    info = run.assess(path,model,tmp_path/"results")
    assert info["dwell_hold_in_budget"]==1 and info["point_coverage"]==7
    assert opened==["train","reserved"]
    with np.load(tmp_path/"results"/"trace-0.npz",allow_pickle=False) as a:
        assert len(a["static_m"])==len(a["point_t_s"])
        motion = dict(t_s=a["pose_t_s"],depth_m=a["depth_m"],setup=cfg["setup"])
        expected = a["dwell_n"]
    np.savez(tmp_path/"motion.npz",**motion)
    run.replay(model,tmp_path/"motion.npz",tmp_path/"prediction")
    with np.load(tmp_path/"prediction"/"prediction.npz") as a:
        np.testing.assert_allclose(a["dwell_n"],expected)
    for changed in (dict(label=expected),dict(setup="other"),dict(depth_m=motion["depth_m"]*3),
                    dict(depth_m=[0,1,0,1,1,1,0])):
        np.savez(tmp_path/"bad.npz",**{**motion,**changed})
        with pytest.raises(ValueError):
            run.replay(model,tmp_path/"bad.npz",tmp_path/"reject")
    assert not (tmp_path/"reject").exists()
    assert opened==["train","reserved"]


def test_freeze_and_refuse_overwrite(study,tmp_path):
    path,cfg,_ = study
    model = tmp_path/"fit"/"model.json"
    run.fit(path,model.parent)
    with pytest.raises(FileExistsError):
        run.fit(path,model.parent)
    write(path,dict(cfg,times_s=[2]))
    with pytest.raises(ValueError,match="registration"):
        run.assess(path,model,tmp_path/"out")
    write(path,cfg)
    policy = tmp_path/"policy.json"
    write(policy,dict(json.loads(policy.read_text()),version="swapped"))
    with pytest.raises(ValueError,match="Policy"):
        run.assess(path,model,tmp_path/"out")
    write(model,dict(run.load_model(model),setup="changed"))
    with pytest.raises(ValueError,match="Changed model"):
        run.load_model(model)


def test_reject_leaks(study,tmp_path):
    path,cfg,opened = study
    cfg["records"][1]["family"]="train"
    write(path,cfg)
    with pytest.raises(ValueError,match="leakage"):
        run.fit(path,tmp_path/"fit")
    assert opened==[]
    cfg["records"][1].update(family="other",directory="train")
    write(path,cfg)
    run.fit(path,tmp_path/"fit")
    with pytest.raises(ValueError,match="Duplicate"):
        run.assess(path,tmp_path/"fit"/"model.json",tmp_path/"out")


def test_reject_source_mix_and_no_holdout(study,tmp_path):
    path,cfg,_ = study
    write(path,dict(cfg,source="measured"))
    with pytest.raises(ValueError,match="mix"):
        run.fit(path,tmp_path/"out")
    write(path,dict(cfg,records=cfg["records"][:1]))
    with pytest.raises(ValueError,match="both"):
        run.fit(path,tmp_path/"out")


def test_point_origin_break_does_not_mask_force(study,tmp_path,monkeypatch):
    path,_,_ = study
    model = tmp_path/"fit"/"model.json"
    run.fit(path,model.parent)
    old = run.load_session
    def reset(folder):
        report,a = old(folder)
        a["reference_id"][-1] = 1
        return report,a
    monkeypatch.setattr(run,"load_session",reset)
    results = run.assess(path,model,tmp_path/"out")
    assert results["point_coverage"]==0 and results["dwell_hold_in_budget"]==1


def test_dwell_prefix():
    a = dwell_features([0,1,2,3],[0,1,1,1],1,0)
    b = dwell_features([0,1,2,5],[0,1,1,0],1,0)
    np.testing.assert_array_equal(a[:3],b[:3])
    np.testing.assert_allclose(a[1:,1],np.exp(-np.arange(3.)))
    assert (b[-1]==0).all()


def test_local_spectrum_matches_rigid_rehearsal_on_irregular_motion():
    from tre_s3.candidate import predict
    from tre_calibrate import spectrum
    t = np.sqrt(np.arange(101.))
    d = np.clip(np.minimum(t-1,9-t),0,2)
    spec = dict(radius_m=1.,cap_fraction=1.,tau_bounds_s=[[1.,4.],[1/8,1/2]],initial_s=[3.,1/3])
    target = dict(method="R",weights=[2.,1.,1/2],taus=[2.,1/4],gain=1.)
    query = dict(t=t,z=d,radius=1.,offset=0.,points=np.zeros((1,2)),card=np.empty(0))
    observed = predict(query,dict(width_m=1.,cap_fraction=1.),target)[0]
    a = dict(t_s=t,fz_n=observed,pair_valid=np.ones(t.shape,bool))
    fit = spectrum.fit_spectrum([(t,d,a,3,7,0)],spec)
    np.testing.assert_allclose(fit["taus"],target["taus"],rtol=1e-5)
    design = spectrum.basis(t,d,1.,fit["taus"])
    np.testing.assert_allclose(spectrum.predict(design,fit),observed,atol=1e-6)
    with pytest.raises(ValueError,match="separated"):
        spectrum.fit_spectrum([],dict(spec,tau_bounds_s=[[1,4],[1,2]]))


def test_registered_spectrum_route(study,tmp_path):
    path,cfg,_ = study
    cfg["spectrum"] = dict(radius_m=1.,cap_fraction=1.,tau_bounds_s=[[1.,4.],[1/8,1/2]],initial_s=[3.,1/3])
    write(path,cfg)
    model = tmp_path/"fit"/"model.json"
    run.fit(path,model.parent)
    run.assess(path,model,tmp_path/"out")
    with np.load(tmp_path/"out"/"trace-0.npz") as z:
        assert np.isfinite(z["spectrum_m"]).all()
        np.savez(tmp_path/"input.npz",t_s=z["pose_t_s"],depth_m=z["depth_m"],setup=cfg["setup"])
        run.replay(model,tmp_path/"input.npz",tmp_path/"replay")
        with np.load(tmp_path/"replay"/"prediction.npz") as pred:
            np.testing.assert_array_equal(z["spectrum_n"],pred["spectrum_n"])


@pytest.fixture
def stop_and_read(tmp_path, monkeypatch):
    """v0.1.3 hold_only: measured pose only before contact, through the hold and after release."""
    cfg = dict(schema="tre-calibration/1",source="synthetic",setup="test",times_s=[0.5,2.0],
               registered_points=False,policy="policy.json",pose_history="hold_only",
               records=[dict(directory="train",family="train",split="fit"),
                        dict(directory="other",family="other",split="fit"),
                        dict(directory="reserved",family="test",split="holdout")])
    write(tmp_path/"policy.json",dict(windows=[[0,.5],[.5,1],[1.5,2],[3,3.5]],min_difference_n=1,max_gap_s=1,
                                      signal_floor_n=1,version="unit"))
    path = tmp_path/"plan.json"
    write(path,cfg)
    shift = {"value": 0.0, "force": 0.0, "invalid_before": False, "drop_early": False}
    depth = {"train": 1.0, "other": 0.6, "reserved": 0.8}

    def load(folder):
        report = dict(source="synthetic",session_id=folder.name,program_id="unit",
                      independent_force=True,actual_pose=True,local_use_confirmed=True,
                      hold=dict(contact_z_m=0,velocity_mps=0),eligible_hold=True,
                      hold_start_s=1,hold_end_s=5,report_sha256="test",
                      max_gap_s=dict(force=1),warnings=[],coverage={})
        k = depth[folder.name]
        t = np.array([0,.5,1,2,3,4,5,5.5,6.])
        valid = np.array([1,0,1,1,1,1,1,0,1],bool)
        d = np.where((t>=1)&(t<=5),k,0.)
        z = -d
        z[~valid] = -0.5*k + shift["value"]                  # estimated motion rows, never observations
        pos = np.column_stack((t*0,t*0,z))
        ft = np.arange(0,6.001,.25)+shift["force"]
        paired = (ft>=1)&(ft<=5)
        if shift["drop_early"]:                              # first paired sample 0.6 s after t0: > 1.5 periods
            keep = ~((ft>1)&(ft<1.4))
            ft, paired = ft[keep], paired[keep]
        force_valid = np.ones(len(ft),bool)
        if shift["invalid_before"]:
            force_valid[np.flatnonzero(ft<1)[-1]] = False
        fz = k*(1+np.exp(-np.clip(ft-1,0,None)/1.0))*((ft>=1)&(ft<=5))   # dwell response from t0 = 1 s
        apos = np.full((len(ft),3),np.nan)
        apos[paired] = [0,0,-k]
        a = dict(pose_t_s=t,t_s=ft,pose_pos_m=pos,pos_m=apos,pose_raw_valid=valid,
                 pose_raw_segment=np.array([1,0,2,2,2,2,2,0,3]),pair_valid=paired,fz_n=fz,
                 force_valid=force_valid)
        return report,a
    monkeypatch.setattr(run,"load_session",load)
    return path,cfg,shift


def test_hold_only_fits_dwell_and_marks_history_candidates(stop_and_read,tmp_path):
    path,cfg,_ = stop_and_read
    run.fit(path,tmp_path/"fit")
    model = json.loads((tmp_path/"fit"/"model.json").read_text(encoding="utf-8"))
    assert model["pose_history"]=="hold_only" and model["memory"] is None and model["spectrum"] is None
    assert set(model["unevaluable"])=={"memory","spectrum"} and model["dwell"]["active"]
    info = run.assess(path,tmp_path/"fit"/"model.json",tmp_path/"results")
    assert info["memory_hold_in_budget"] is None
    result = json.loads((tmp_path/"results"/"assessment.json").read_text(encoding="utf-8"))
    rec = result["records"][0]
    assert set(rec["force"])=={"static","dwell"} and rec["unevaluable"]==model["unevaluable"]
    assert rec["force"]["dwell"]["hold"]["passed"] in (True,False)


def test_hold_only_ignores_estimated_motion(stop_and_read,tmp_path):
    """Shifting every estimated pose row by 1 mm must leave the model and the assessment unchanged."""
    path,cfg,shift = stop_and_read
    outputs = []
    for value in (0.0, 0.001):
        shift["value"] = value
        root = tmp_path/str(value)
        run.fit(path,root/"fit")
        run.assess(path,root/"fit"/"model.json",root/"results")
        result = json.loads((root/"results"/"assessment.json").read_text(encoding="utf-8"))
        result.pop("digest")
        for rec in result["records"]:
            rec.pop("force_replay_ms")                     # wall-clock timing, differs on every run
        outputs.append([(root/"fit"/"model.json").read_bytes(),result,(root/"results"/"trace-0.npz").read_bytes()])
    assert outputs[0]==outputs[1]


@pytest.mark.parametrize("change",["full_history","spectrum","points","unknown"])
def test_hold_only_boundaries(stop_and_read,tmp_path,change):
    """Stop-and-read records are refused unless the plan declares hold_only; hold_only refuses history-based routes."""
    path,cfg,_ = stop_and_read
    if change=="full_history":
        cfg = {k:v for k,v in cfg.items() if k!="pose_history"}
    elif change=="spectrum":
        cfg = dict(cfg,spectrum=dict(radius_m=.005,cap_fraction=.45,tau_bounds_s=[[.16,2.2],[.009,.145]],
                                     initial_s=[.5,.06]))
    elif change=="points":
        cfg = dict(cfg,registered_points=True)
    else:
        cfg = dict(cfg,pose_history="partial")
    write(path,cfg)
    with pytest.raises(ValueError):
        run.fit(path,tmp_path/"fit")
    assert not (tmp_path/"fit").exists()


def test_hold_only_keeps_window_origin_at_measured_hold_start(stop_and_read,tmp_path):
    """Force clock one fraction of a period late: t0 stays hold_start_s; points are inserted, windows do not move."""
    from tre_hold import Policy, measure
    path,cfg,shift = stop_and_read
    shift["force"] = 0.1
    run.fit(path,tmp_path/"fit")
    run.assess(path,tmp_path/"fit"/"model.json",tmp_path/"results")
    rec = json.loads((tmp_path/"results"/"assessment.json").read_text(encoding="utf-8"))["records"][0]
    assert rec["score_interval_s"]==[1,5] and "hold_unevaluable" not in rec
    assert np.isclose(rec["score_offset_s"],0.1) and np.isclose(rec["score_end_offset_s"],0.15)
    policy = Policy.read(path.parent/"policy.json")
    k, ft = 0.8, np.arange(0,6.001,.25)+0.1
    inner = ft[(ft>=1)&(ft<=5)]
    f = lambda tt: k*(1+np.exp(-(tt-1)))
    before, after = ft[ft<1][-1], inner[0]
    f0 = 0. + (1-before)/(after-before)*(f(after)-0.)          # straddling reading before t0 is unloaded (zero)
    grid = np.r_[1,inner,5]
    values = np.r_[f0,f(inner),f(inner[-1])+(5-inner[-1])/(ft[ft>5][0]-inner[-1])*(0-f(inner[-1]))]
    expected = measure(grid,values,1,5,policy)
    got = rec["force"]["dwell"]["hold"]["reference"]
    assert np.isclose(got["E"],expected["E"]) and np.isclose(got["D3"],expected["D3"])
    shifted = measure(inner,f(inner),inner[0],inner[-1],policy)  # what a moved origin would report
    assert not np.isclose(got["E"],shifted["E"])


@pytest.mark.parametrize("fault",["invalid_before","late"])
def test_hold_only_offset_or_invalid_straddle_is_not_evaluable(stop_and_read,tmp_path,fault):
    path,cfg,shift = stop_and_read
    shift.update(force=0.1,invalid_before=fault=="invalid_before",drop_early=fault=="late")
    run.fit(path,tmp_path/"fit")
    info = run.assess(path,tmp_path/"fit"/"model.json",tmp_path/"results")
    rec = json.loads((tmp_path/"results"/"assessment.json").read_text(encoding="utf-8"))["records"][0]
    assert "not evaluable" in rec["hold_unevaluable"]
    assert all(s["hold"]["unobservable"]==rec["hold_unevaluable"] for s in rec["force"].values())
    assert info["dwell_hold_in_budget"]==0
