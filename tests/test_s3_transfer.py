"""Analytic, dimensionless controls for the aggregate two-body transfer protocol."""
import numpy as np
import pytest
from scipy.optimize import least_squares

from tre_s3.candidate import fit_spectrum, memory, predict, series_response


def test_equal_bodies_analytic_step_and_repeated_poles():
    t = np.arange(6.)
    volume = np.ones_like(t)
    law = dict(weights=[1.,1.,1.],taus=[1.,2.])
    prior = np.array([*law["weights"],*law["taus"]])
    f, compressed, state = series_response(t,volume,law,prior)
    np.testing.assert_allclose(f,(1+np.exp(-t)+np.exp(-t/2))/2)
    np.testing.assert_allclose(compressed,volume/2)
    assert np.isfinite(state).all()


def test_series_static_and_swap_symmetry():
    t = np.arange(6.)
    volume = np.minimum(t,2)
    a = dict(weights=[2.,0.,0.],taus=[1.,2.])
    b = dict(weights=[1.,0.,0.],taus=[1.,2.])
    def response(x,y):
        return series_response(t,volume,x,np.r_[y["weights"],y["taus"]])
    f, compressed, _ = response(a,b)
    np.testing.assert_allclose(f,volume*2/3)
    np.testing.assert_allclose(compressed,volume/3)
    a["weights"][1] = 1.
    b["weights"][2] = 2.
    f, v, _ = response(a,b)
    g, u, _ = response(b,a)
    np.testing.assert_allclose(f,g)
    np.testing.assert_allclose(v+u,volume)


def test_series_passivity_required():
    x = np.arange(3.)
    with pytest.raises(ValueError):
        series_response(x,x,dict(weights=[1.,1.],taus=[1.]),np.array([0.,1.,1.,1.,1.]))


def test_train_only_recovery_and_budget():
    t = np.arange(64.)/4
    v = np.minimum(t, 1.)
    f = v+memory(t,v,2.)+memory(t,v,.5)
    data = [dict(card=np.empty(0),t=t,z=np.sqrt(v),radius=1/np.pi,fi=np.arange(len(t)),force=f)]
    settings = dict(cap_fraction=2.,transfer=dict(tau_bounds_s=[[1.,4.],[.25,1. - np.finfo(float).eps]],
                    max_iterations=len(t),tolerance=np.finfo(float).eps**.75))
    fit = fit_spectrum(data,settings,[3.,.75],least_squares)
    np.testing.assert_allclose(fit["taus"],[2.,.5],rtol=np.sqrt(np.finfo(float).eps))
    assert sum(fit["weights"][1:]) <= settings["cap_fraction"]*fit["weights"][0]+np.finfo(float).eps
    data[0]["card"] = np.ones(5)
    with pytest.raises(ValueError):
        fit_spectrum(data,settings,[3.,.75],least_squares)


def test_series_prefix_and_hidden_future():
    t = np.arange(6.)
    volume = np.minimum(t, 1.)
    q = dict(t=t, z=volume, points=np.eye(2), card=np.ones(5), radius=1., offset=0.)
    model = dict(method="R",taus=[1.,2.],weights=[1.,1.,1.],gain=1.)
    cfg = dict(transfer={},width_m=1.,cap_fraction=2.)
    full = predict(q,cfg,model)
    for i in range(1,len(t)):
        short = predict(dict(q,t=t[:i],z=volume[:i]),cfg,model)
        for a,b in zip(full,short):
            np.testing.assert_allclose(a[:i],b,atol=np.finfo(float).eps*len(t))
    with pytest.raises(ValueError):
        predict(dict(q,card=np.ones(3)),cfg,model)


def test_legacy_and_new_card_interfaces_are_separate():
    t = np.arange(5.)
    q = dict(t=t,z=np.minimum(t,1.),points=np.eye(2),offset=0.,radius=1.,card=np.ones(3))
    model = dict(method="P",weights=[1.,1.],taus=[1.],gain=1.)
    cfg = dict(width_m=1.,cap_fraction=1.)
    legacy = predict(q,cfg,model)
    new = predict(dict(q,card=np.ones(5)),dict(cfg,transfer={}),model)
    assert not np.allclose(legacy[0],new[0])
    for a,b in zip(legacy,predict(q,cfg,model)):
        np.testing.assert_array_equal(a,b)
