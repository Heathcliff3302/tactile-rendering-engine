"""Analytic identities independent of any instrument, physical profile or material data."""
import numpy as np
import pytest

from tre_hold import Policy, Unobservable, compare, measure, pair_verdict
from tre_hold.__main__ import controls
from tre_calibrate import features, predict_force


@pytest.fixture
def policy():
    # Dimensionless unit-time bins; not an experiment specification.
    return Policy(tuple((i,i+1) for i in range(4)),1,1,1,"unit-test")


def test_controls(policy):
    assert all(controls(policy).values())


def test_irregular_linear_trace(policy):
    t = np.sort(np.r_[np.arange(5), np.sqrt(np.arange(2,4))])
    f = 2*(len(t)-t)
    r = measure(t,f,0.,4.,policy)
    assert r["D8"] == pytest.approx(4.)
    assert r["D18"] == pytest.approx(6.)
    a = compare(t,f,f+t,0.,4.,policy)
    assert a["force_rmse_n"] == pytest.approx(4/np.sqrt(3))
    assert not a["passed"] and "shape" in a["failed"]


def test_invalid_reference_vs_missing_prediction(policy):
    t = np.arange(5.)
    with pytest.raises(Unobservable):
        measure(t,t,0.,2.,policy)
    with pytest.raises(Unobservable):
        measure(t,t,0.,4.,policy,valid=t!=2)
    with pytest.raises(ValueError):
        measure(t[::-1],t,0.,4.,policy)
    p = t.copy()
    p[2] = np.nan
    assert compare(t,t,p,0.,4.,policy)["failed"] == ["prediction"]
    with pytest.raises(Unobservable):
        measure(t,t,0.,5.,policy)


def test_weak_and_unmatched(policy):
    t = np.arange(5.)
    zero = compare(t,t*0,t*0,0.,3.,policy)
    ramp = compare(t,t,t,0.,3.,policy)
    assert zero["predicted"]["Q"] is None and zero["predicted"]["R"] is None
    assert pair_verdict(zero,ramp,"D18",policy)["status"]=="insufficient"
    assert pair_verdict(zero,ramp,"D3",policy)["reason"]=="unmatched_endpoints"
    assert pair_verdict(zero,ramp,"D8",policy,uncertainty_pair=2)["status"]=="insufficient"
    assert pair_verdict(zero,ramp,"D8",policy,uncertainty_single=1)["status"]=="fail"


def test_causal_state_and_prediction():
    t = np.arange(5.)
    d = np.minimum(t,1.)
    other = np.r_[t[:3],t[3:]**2]
    release = np.r_[d[:3],0.,0.]
    for clock,depth in ((t,d),(other,release)):
        x = features(clock,depth,[1.])
        f = predict_force(clock,depth,[1.],[1.,1.])
        assert np.array_equal(x[:3],features(t[:3],d[:3],[1.]))
        assert np.array_equal(f[:3],predict_force(t[:3],d[:3],[1.],[1.,1.]))
        assert f[0]==0 and f[1]>f[2]>0
    assert f[-1]==0
    assert np.allclose(features(t,d,[])[:,0],d**1.5)


def test_refuse_invalid_initial_state_and_policy(policy):
    with pytest.raises(ValueError):
        features([0.,1.],[1.,1.],[1.])
    with pytest.raises(ValueError):
        features([0.,1.],[0.,1.],[1.,1.])
    with pytest.raises(ValueError):
        Policy(policy.windows,0,1,1,"test")
    with pytest.raises(ValueError):
        Policy(policy.windows[::-1],1,1,1,"test")
