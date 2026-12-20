"""Regression checks for the separately versioned direction diagnostic."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmark.run_m0prime import EPISODES
from episode_contract import EpisodeV2, contact_b
from forward_models.analytic_ab import AnalyticABBaseline
from tools.s2_direction import DirectedBaseline, resolve_direction
from tre_config import param

CASE = param("tests.s2_direction")


def scene(v):
    return {"source_layer1":{"scenario":{"program_type":"ball_stroke","direction_world":v}}}


@pytest.mark.parametrize("v",[None,[],[0,0,0],[np.nan,0,0],[0,0,1],[1,1,1]])
def test_invalid_direction(v):
    with pytest.raises(ValueError):
        resolve_direction(scene(v))


def test_direction_conflict():
    with pytest.raises(ValueError):
        resolve_direction({**scene([1,0,0]),"stroke_direction_world":[0,1,0]})


@pytest.mark.parametrize("axis", ["x","y"])
@pytest.mark.skipif(not (EPISODES.parent/"matrix.json").exists(), reason="requires S2 training inputs")
def test_force_and_marker_projection(axis,monkeypatch):
    pattern = CASE["episode_prefix"] + axis + "*"
    sample = sorted(EPISODES.glob(pattern))[0]
    query = EpisodeV2.load(sample).query()
    baseline = AnalyticABBaseline()
    old = baseline.predict(query)
    frames,grid,meta = baseline._record(query)
    direction = resolve_direction(meta)
    np.testing.assert_allclose(direction,[1,0,0] if axis=="x" else [0,1,0])
    contact = np.isfinite(old.fn)
    sliding = query.b[:,contact_b.COLUMN_NAMES.index("tangential_sliding")].astype(bool) & contact
    assert sliding.any()
    rot = Rotation.from_quat(query.pose_body[:,3:],scalar_first=True).as_matrix()
    basis = np.stack([np.column_stack([frames[f"{name}_{a}"] for a in "xyz"])
                      for name in ("normal_contact","t1","t2")],axis=2)
    delta=[]
    for sign in (-1,1):
        # Vary the donor record, never the prediction target or sample identifier.
        monkeypatch.setattr(AnalyticABBaseline,"_record",
                            lambda self,q: (frames,grid,scene(sign*direction*2)))
        pred = DirectedBaseline().predict(query)
        expected = -query.a.get("friction_kinetic")*old.fn[sliding,None]*sign*direction
        world = np.einsum("tij,tj->ti",rot[sliding],(pred.force_body_n-old.force_body_n)[sliding])
        np.testing.assert_allclose(world,expected,atol=1e-10)
        contact_delta = np.einsum("tji,tj->ti",basis[sliding],expected)
        np.testing.assert_allclose((pred.force_contact_n-old.force_contact_n)[sliding],contact_delta,atol=1e-10)
        np.testing.assert_allclose(pred.marker_disp_px[~sliding],old.marker_disp_px[~sliding],atol=1e-10)
        delta.append((pred.marker_disp_surface_m-old.marker_disp_surface_m)[sliding])
    assert np.nanmax(abs(delta[0]))>0
    np.testing.assert_allclose(delta[0],-delta[1],atol=1e-12)
