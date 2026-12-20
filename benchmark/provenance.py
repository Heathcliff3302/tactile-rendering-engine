"""Content identity for a complete, ordered M0' matrix. No host paths or run times."""
from tre_config import param, profile_digest
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from episode_contract.frames import record_content_hash
from world.variant import active_variant

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("world", "contact_field", "episode_contract", "benchmark", "synth", "forward_models")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def method(root=ROOT):
    paths = [p for package in PACKAGES for p in (root / package).glob("*.py")]
    paths.append(root / "experiments/l3_g6_run.py")
    paths.extend((root / "tre_config").glob("*.py"))
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return digest(files)


def specification():
    from episode_contract.episode import _contract_hashes
    from synth.layer3_gen import press_scenarios, stroke_scenarios, kinematic_name, GenConfig
    from synth.library import synthetic_materials_a
    from world.camera_clock import FPS
    from world.fingertip import FingertipModel

    FingertipModel().mj_assets()
    scenarios = press_scenarios() + stroke_scenarios()
    materials = synthetic_materials_a()
    return dict(method=method(), profile_digest=profile_digest(), variant=active_variant().ref(), contracts=_contract_hashes(),
                runtime=dict(python=platform.python_version(), **{k: version(k) for k in ("numpy","scipy","mujoco")}),
                units=["m", "s", "N", "px"], fps=FPS, generator=vars(GenConfig()),
                scenarios=[(kinematic_name(s), s.to_dict()) for s in scenarios],
                materials=[a.to_dict() for a in materials],
                order=[(f"{a.material_id}__{kinematic_name(s)}", param("matrix.seed_stride")*k+m)
                       for k, s in enumerate(scenarios) for m, a in enumerate(materials)])


def arrays_hash(path, exclude=()):
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate array")
        for key in sorted(z.files):
            if key in exclude:
                continue
            a = z[key]
            h.update(json.dumps([key, a.dtype.str, a.shape, a.nbytes]).encode())
            h.update(a.tobytes(order="C"))
    return h.hexdigest()


def inspect(root, spec=None):
    root = Path(root)
    spec = specification() if spec is None else spec
    records = root.parent / "records"
    expected = dict(spec["order"])
    require(len(expected) == len(spec["order"]) == param("matrix.episodes"), "matrix identity")
    require({p.name for p in root.iterdir()} == set(expected), "missing or extra episode")
    names = dict(spec["scenarios"])
    require(len(names) == param("matrix.records") and {p.name for p in records.iterdir()} == set(names), "record inventory")
    hashes = {}
    for name, program in names.items():
        rec = records / name
        require(rec.resolve().parent == records.resolve(), "record escape")
        world = read(rec / "world.json")
        require(digest(world["scenario"]) == digest(program), "program mismatch")
        require(world["fingertip_variant"] == spec["variant"], "variant mismatch")
        hashes[name] = record_content_hash(rec)
    samples = []
    for name, seed in spec["order"]:
        episode = root / name
        require(episode.resolve().parent == root.resolve(), "episode escape")
        meta = read(episode / "episode.json")
        kin = meta["tags"]["kinematics"]
        ref = meta["field_ref"]
        require(meta["episode_id"] == name == meta["a"]["material_id"] + "__" + kin, "sample identity")
        require(meta["tags"]["seed"] == seed and meta["tags"]["generator_config"] == spec["generator"],
                "seed or generator mismatch")
        require(kin in hashes and (episode / ref["record_dir"]).resolve() == (records / kin).resolve(),
                "wrong upstream record")
        require(hashes[kin] == ref["content_hash"] and ref["fingertip_variant"] == spec["variant"],
                "upstream content mismatch")
        samples.append((name, digest(meta), arrays_hash(episode / "arrays.npz")))
    return dict(schema="matrix-content/v2", episodes=len(samples), records=len(hashes),
                method=spec["method"], variant=spec["variant"], specification=digest(spec),
                upstream=digest(hashes), samples=digest(samples), sha256=digest([spec, hashes, samples]))


def seal(root, spec):
    require(digest(specification()) == digest(spec), "method or input changed during generation")
    fp = inspect(root, spec)
    (root.parent / "matrix.json").write_text(json.dumps(
        dict(spec=spec, fingerprint=fp, strict_load=len(spec["order"])), indent=2), encoding="utf-8")


def verified(root):
    manifest = read(root.parent / "matrix.json")
    fp = inspect(root)
    require(manifest["strict_load"] == param("matrix.episodes") and digest(manifest["spec"]) == fp["specification"]
            and fp == manifest["fingerprint"], "stale dataset or method")
    return fp


def bind(report, fp):
    require(report.get("dataset") == fp, "stale or unbound report")
    require(report.get("result_digest") == digest({k:v for k,v in report.items() if k != "result_digest"}),
            "report content changed")
    return report
