"""Fit each model on a split's training side, score it on the held-out side."""

from __future__ import annotations

import hashlib
import time

from .metrics import Accumulator, accumulate, summarise

REPORT_SCHEMA = "tre-benchmark-report/v1"


def dataset_fingerprint(episodes) -> str:
    digest = hashlib.sha256()
    for e in sorted(episodes, key=lambda e: e.episode_id):
        digest.update(e.episode_id.encode())
        digest.update(e.force_n.tobytes())
    return digest.hexdigest()[:16]


def evidence_class(episodes) -> str:
    """Synthetic data can only check the pipeline; it says nothing about the fingertip."""
    if all(e.synthetic for e in episodes):
        return "pipeline_check_only"
    if any(e.synthetic for e in episodes):
        return "mixed_synthetic_and_real"
    return "real_fingertip_data"


def evaluate(model, train, test) -> dict:
    t0 = time.perf_counter()
    model.fit(train)
    fit_s = time.perf_counter() - t0
    acc = Accumulator()
    predict_s, frames = 0.0, 0
    for episode in test:
        query = episode.query()
        t1 = time.perf_counter()
        pred = model.predict(query)
        predict_s += time.perf_counter() - t1
        frames += query.n_frames
        accumulate(acc, episode, pred)
    result = summarise(acc)
    result.update({
        "model_id": model.model_id,
        "role": model.role,
        "fit_s": round(fit_s, 3),
        "inference_ms_per_frame": round(1e3 * predict_s / max(frames, 1), 4),
        "test_frames": frames,
    })
    return result


def benchmark(model_factories, splits: dict) -> dict:
    """``model_factories``: callables returning a fresh model; ``splits``: name -> (train, test)."""
    everything = {e.episode_id: e for train, test in splits.values() for e in [*train, *test]}
    report = {
        "schema": REPORT_SCHEMA,
        "evidence_class": evidence_class(everything.values()),
        "dataset_fingerprint": dataset_fingerprint(everything.values()),
        "splits": {},
    }
    for name, (train, test) in splits.items():
        rows = [evaluate(factory(), train, test) for factory in model_factories]
        report["splits"][name] = {
            "train_episodes": len(train),
            "test_episodes": len(test),
            "test_materials": sorted({e.material.material_id for e in test}),
            "results": rows,
        }
    return report
