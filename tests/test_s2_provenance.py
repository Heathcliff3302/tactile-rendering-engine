"""Fast counterexamples for the S2 measurement chain."""
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.provenance import arrays_hash, bind, digest, inspect, read, verified
from contact_field.objects import HalfSpace, Sphere
from contact_field.prediction import MeshGap, gap_mesh
from tre_config import param

CASE = param("tests.s2_provenance")

BASE = Path(__file__).resolve().parents[1] / "experiments/layer3"


@pytest.mark.parametrize("obj", [HalfSpace(), HalfSpace(normal_vec=(0,1,0)), Sphere()])
def test_accelerated_distance_respects_mesh_and_rotation(obj):
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(CASE["seed"])
    vertices = rng.normal(0, CASE["scale_m"], (CASE["vertices"], 3))
    search = MeshGap(vertices, obj)
    for R in Rotation.random(CASE["rotations"], random_state=rng).as_matrix():
        for t in rng.normal(0, CASE["scale_m"], (CASE["translations"], 3)):
            got = search(R, t)
            expected = gap_mesh(vertices, R, t, obj)
            assert got[1] == expected[1]
            assert got[0] == pytest.approx(expected[0], abs=1e-14, rel=0)


def test_mesh_gap_tie_and_tangency():
    V = np.array(CASE["points_m"])
    for obj in (Sphere(), HalfSpace()):
        args = np.eye(3), np.zeros(3)
        assert MeshGap(V,obj)(*args) == gap_mesh(V,*args,obj)


def test_array_identity_ignores_compression_and_detects_payload_change(tmp_path):
    p = tmp_path / "arrays.npz"
    x = np.arange(CASE["sample_size"], dtype=float)
    np.savez(p, sample=x)
    old = arrays_hash(p)
    np.savez_compressed(p, sample=x)
    assert arrays_hash(p) == old
    x[2] *= -1
    np.savez_compressed(p, sample=x)
    assert arrays_hash(p) != old


def test_old_reports_and_modified_results_are_rejected():
    fp = {"sha256":"old"}
    r = {"dataset":fp, "g6":{"status":"fail"}}
    r["result_digest"] = digest(r)
    assert bind(r, fp) == r
    with pytest.raises(ValueError, match="stale"):
        bind(r, {"sha256":"new"})
    r["g6"]["status"] = "pass"
    with pytest.raises(ValueError, match="changed"):
        bind(r, fp)


@pytest.mark.skipif(not (BASE / "matrix.json").is_file(), reason="full matrix not generated")
def test_real_matrix_change_with_same_name(tmp_path, monkeypatch):
    # Intercept one read with the modified payload from a separate directory. Leave the source untouched.
    import benchmark.provenance as audit
    src = BASE/"episodes"/read(BASE/"inputs.json")["order"][0][0]/"arrays.npz"
    copy = tmp_path/src.parent.name/src.name
    copy.parent.mkdir()
    with np.load(src) as z:
        data = {k:z[k] for k in z.files}
    data["out_force_body_n"] *= -1
    np.savez_compressed(copy, **data)
    assert arrays_hash(copy) != arrays_hash(src)
    monkeypatch.setattr(audit, "arrays_hash", lambda p: arrays_hash(copy if p == src else p))
    with pytest.raises(ValueError, match="stale"):
        verified(BASE / "episodes")


@pytest.mark.skipif(not (BASE / "matrix.json").is_file(), reason="full matrix not generated")
def test_one_missing_episode(monkeypatch):
    root = BASE/"episodes"
    before = Path.iterdir
    missing = read(BASE/"inputs.json")["order"][-1][0]
    def omit_one(path):
        return (p for p in before(path) if path != root or p.name != missing)
    monkeypatch.setattr(Path, "iterdir", omit_one)
    with pytest.raises(ValueError, match="missing or extra"):
        inspect(root)


@pytest.mark.skipif(not (BASE / "m0prime_report.json").is_file(), reason="full benchmark not run")
def test_reports_belong_to_this_exact_matrix():
    fp = verified(BASE / "episodes")
    g6 = bind(read(BASE / "g6_report.json"), fp)
    report = bind(read(BASE / "m0prime_report.json"), fp)
    assert report["g6_digest"] == g6["result_digest"]
    assert report["splits"] == CASE["splits"]
