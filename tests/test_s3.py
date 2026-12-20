"""Dimensionless identities, separation and rejection tests. No instrument or plan."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tre_s3 import candidate, hidden
from tre_s3.controls import lag
from tre_s3.isolation import PUBLIC, Runner
from tre_s3.metrics import aggregate, block, dual, select
from tre_s3.plan import external, identifiable, save, schedule, summary
from tre_s3.signals import check_output, hold_bounds, inputs, valid_motion


def law():
    return dict(equilibrium_pa_m=1., branches_pa_m=[1., 1.], tau_s=[1., 2.])


def test_step_exponential_and_free_release():
    t = np.arange(6.)
    x = np.ones_like(t)
    x[-1] = 0.
    p, xf, error = hidden.integrate(x[:, None], t[1], law(), None)
    np.testing.assert_allclose(p[:-1, 0], 1+np.exp(-t[:-1])+np.exp(-t[:-1]/2))
    np.testing.assert_array_equal(xf[:, 0], x)
    assert p[-1, 0] == error == 0


def test_identical_bodies_each_take_half_and_balance():
    x = np.array([[0.,0.],[1.,0.],[2.,1.],[2.,1.],[0.,0.]])
    p, xf, balance = hidden.integrate(x, 1., law(), law())
    rigid = hidden.integrate(x, 1., law(), None)[0]
    np.testing.assert_allclose(xf, x/2)
    np.testing.assert_allclose(p, rigid/2)
    assert balance == pytest.approx(0)


def test_series_redistribution_and_static_limit():
    fixed = dict(law(), branches_pa_m=[0.,0.])
    x = np.ones((5, 1))
    p, xf, _ = hidden.integrate(x, 1., law(), fixed)
    assert xf[-1] > xf[0] and p[-1] < p[0]
    np.testing.assert_allclose(p+xf, x)
    p, xf, _ = hidden.integrate(x, 1., fixed, fixed)
    np.testing.assert_allclose(p, x/2)
    np.testing.assert_allclose(xf, x/2)


def test_nonphysical_law_rejected():
    for k, v in (("tau_s", [0.,1.]), ("branches_pa_m", [-1.,1.]), ("equilibrium_pa_m", 0.)):
        with pytest.raises(ValueError):
            hidden.coefficients(dict(law(), **{k:v}), 1.)


def test_truth_and_candidate_have_no_project_imports():
    for module in (hidden, candidate):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        names = {a.name for node in ast.walk(tree) if isinstance(node,ast.Import) for a in node.names}
        names.update(node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom))
        assert names <= {"math","io","json","numpy","time","sys","scipy.optimize"}


def test_family_leak_including_material_and_length():
    r = dict(family=("p","d","v"), split="train", material="rigid", hold_s=1.)
    assert summary([r,dict(r,hold_s=2.)])["families"] == {"train":1}
    for card in ("rigid","object"):
        with pytest.raises(ValueError):
            summary([r, dict(r,hold_s=2.,split="joint",material=card)])
    assert not identifiable([r,r],dict(speeds_mps={"v":1.}))
    with pytest.raises(ValueError):
        schedule(dict(source="measured"))


def test_clock_backoff_and_gaps():
    t = np.arange(7.)
    z = np.array([0.,1.,2.,2.,2.,1.,0.])
    policy = SimpleNamespace(max_gap_s=1.)
    criteria = dict(velocity_mps=0., minimum_hold_s=2., drift_m=0.)
    assert hold_bounds(t,z,criteria,policy) == (2.,4.)
    with pytest.raises(ValueError):
        hold_bounds(t,t,criteria,policy)
    with pytest.raises(ValueError):
        hold_bounds(t*2,z,criteria,policy)
    assert lag(t,z,z)==0 and lag(t,z,np.r_[0.,z[:-1]])==1


def test_point_mask_and_force_sign():
    v = np.array([[False,True]])
    values = np.array([[[np.nan,np.nan],[0.,0.]]])
    obs = dict(t=np.zeros(1),points=np.zeros((2,2)),visible=v,motion=values)
    assert valid_motion(values,v) and not valid_motion(np.nan_to_num(values),v)
    check_output(obs,np.ones(1),np.zeros_like(values))
    for f in (np.zeros(0),-np.ones(1),np.ones((1,3)),np.array([np.nan])):
        with pytest.raises(ValueError):
            check_output(obs,f,np.zeros_like(values))


def query():
    return dict(t=np.arange(6.), z=np.array([0.,1.,2.,2.,1.,0.]), offset=0., radius=1.,
                points=np.eye(2), card=np.ones(3))


@pytest.mark.parametrize("method,taus", [("B0",[]),("B1",[]),("P",[1.]),("R",[1.,2.])])
def test_prefix_and_state_causal(method,taus):
    q = query()
    model = dict(method=method, taus=taus, gain=1., weights=[1.]*(1+len(taus)))
    settings = dict(width_m=1.,cap_fraction=1.)
    def run(v):
        return candidate.predict(v,settings,model)
    expected = run(q)
    for j in range(1,len(q["t"])):
        prefix = run(dict(q,t=q["t"][:j],z=q["z"][:j]))
        altered = run(dict(q,t=np.r_[q["t"][:j],q["t"][j:]*2],z=np.r_[q["z"][:j],-q["z"][j:]]))
        for ref, short, other in zip(expected,prefix,altered):
            np.testing.assert_allclose(ref[:j],short)
            np.testing.assert_allclose(ref[:j],other[:j])


def test_private_inputs_never_forwarded():
    q = query()
    full = dict(q,force=np.ones_like(q["t"]), delay=1., hold_s=1., scenario="secret")
    assert set(inputs(full)) == set(PUBLIC) == set(q)


def test_pipe_prediction_without_labels_and_read_guard(tmp_path):
    # No hidden data files exist. Access to the worker's own source is also rejected.
    settings = dict(width_m=1.,cap_fraction=1.)
    runner = Runner(tmp_path/"worker",dict(fit=settings,criteria=dict(timeout_s=None)))
    assert runner.call("guard",[],probe="candidate.py")
    model = dict(method="P",taus=[1.],weights=[1.,1.],gain=1.)
    out = runner.call("predict",[query()],model=model)
    assert np.array_equal(out["f0"],candidate.predict(query(),settings,model)[0])
    with pytest.raises(ValueError):
        runner.call("predict",[dict(query(),force=[])],model=model)


def test_equal_weight_not_replica_count():
    a = dict(family="a",program="a",value=1.)
    b = dict(family="b",program="b",value=0.)
    assert aggregate([a,a,a,b],lambda r:r["value"]) == .5


def test_simplicity_preference_and_timing_veto():
    criteria = dict(simplicity_margin=.5, near_tie=0.)
    simple = dict(method="B1", dual=True, causal=True, repeatable=True, experience=False,
                  loss=1.,latency_us={"p95":1.},parameters=1)
    complex_model = dict(simple,method="R",loss=.75,experience=True)
    assert select([simple,complex_model],criteria,False)==simple
    assert select([simple,complex_model],criteria,True)==complex_model
    assert select([simple],criteria,True) is None
    assert select([dict(simple,causal=False)],criteria,False) is None


def test_failed_replicas_never_majority_voted():
    missing = dict(family="f",program="p",success=False,reason="lost",invalid_prediction=True)
    result = block([missing],{})
    assert result["failed_programs"] == ["p"] and result["failed_replicas"] == 1
    assert not dual(result, {}, dict(minimum_rate=1.))


def test_exclusive_outputs(tmp_path):
    with pytest.raises(ValueError):
        external(Path(__file__))
    p = tmp_path/"result.json"
    save(p,{})
    with pytest.raises(FileExistsError):
        save(p,{})
