"""Integration and counterexamples for S2-r2 and its immutable matrix."""
import ast
import copy
from pathlib import Path

import numpy as np
import pytest

from benchmark.run_m0prime import EPISODES, REPORT
from benchmark.provenance import digest, read
from benchmark.l3_metrics import COL
from episode_contract import EpisodeV2
from tools.s2_score import version, marker_variant
from tools.s2_direction import body_check
from tools.s2_models import AnalyticR2, ResidualR2, UnloadR2, NoMemoryR2
from tre_config import param

CASE = param("tests.s2_r2")


def test_twelve_gate_expressions_are_the_original_ones():
    def assignments(path):
        text = (Path(__file__).resolve().parents[1]/path).read_text(encoding="utf-8")
        return [ast.dump(n) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Assign)
                and ast.unparse(n.targets[0]).startswith(("gates","g11_","g12_","(G11_PX", "G11_PX"))]
    frozen = assignments("benchmark/run_m0prime.py")
    assert len(frozen) >= 15
    assert frozen == assignments("tools/s2_score.py")


@pytest.fixture(scope="module")
def examples():
    if not (EPISODES.parent/"matrix.json").is_file():
        pytest.skip("S2 training matrix not created")
    pressed = EPISODES/CASE["press"]
    stroke = sorted(EPISODES.glob(CASE["stroke"]))[0]
    return [EpisodeV2.load(d) for d in [pressed, stroke]]


def test_g9_subpixel_release_remains_without_force(examples):
    q=examples[0].query()
    real=AnalyticR2().predict(q)
    shifted=UnloadR2().predict(q)
    nominal=q.b[:,COL["normal_state_releasing"]].astype(bool) & q.b[:,COL["contact_present"]].astype(bool)
    invisible=nominal & np.isnan(real.fn)
    exposed=nominal & np.isfinite(real.fn)
    assert invisible.any() and exposed.any()
    assert np.isnan(shifted.force_contact_n[invisible]).all()
    assert (shifted.force_body_n[invisible]==0).all()
    np.testing.assert_allclose(shifted.fn[exposed],CASE["release_scale"]*real.fn[exposed])
    np.testing.assert_allclose(shifted.force_contact_n[~nominal],real.force_contact_n[~nominal],equal_nan=True)


@pytest.mark.parametrize("model",[ResidualR2, NoMemoryR2, UnloadR2])
def test_corrected_body_components_and_sign(examples, model):
    m=model()
    m.fit(examples)
    for ep in examples:
        q=ep.query()
        out=m.predict(q)
        frames=m.base._record(q)[0]
        assert body_check(q,out,frames)<1e-10
        bad=copy.copy(out)
        bad.force_body_n=-out.force_body_n
        assert body_check(q,bad,frames)>CASE["min_error_n"]
    if isinstance(m,ResidualR2):
        assert isinstance(marker_variant(m,w_marker=None).base,AnalyticR2)


@pytest.mark.skipif(not REPORT.exists(),reason="requires complete S2-r2 report")
def test_r2_is_bound_to_both_source_sets():
    r=read(REPORT)
    assert r["scorer"]=="S2-r2"
    assert r["scoring_files"]==version()
    assert r["revision"]==digest([r["dataset"],version()])
    assert max(r["body_error_max_n"].values())<1e-9
    mutated=dict(version(),**{"s2_models.py":"0"*64})
    assert digest([r["dataset"],mutated])!=r["revision"]
