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
