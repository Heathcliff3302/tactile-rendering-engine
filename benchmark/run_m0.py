"""M0: prove the measuring instrument works, on declared synthetic data.

    python -m benchmark.run_m0

M0 gates check the benchmark, not any candidate model:

1. ``oracle_at_noise_floor``     the generator's own noise-free re-run scores at the noise level
2. ``zero_is_worst``             every non-reference model beats predicting nothing (markers, Fz)
3. ``sabotage_detected``         a deliberately wrong model (marker field flipped) is caught
4. ``splits_disjoint``           held-out materials / locations never appear in training
5. ``labelled_synthetic``        the report says it is a pipeline check, not evidence

Which baseline wins on synthetic data is reported but is NOT a gate: the
generator is ours, so that ranking says nothing about the real fingertip.
"""

from __future__ import annotations
from tre_config import param

import json
import sys
from pathlib import Path

from forward_models import HertzHalfSpaceBaseline, KNNModel, SynthOracle, ZeroModel
from forward_models.base import Prediction
from synth import SynthConfig, make_dataset

from .run import benchmark, evaluate
from .splits import split_by_material, split_by_tag

HELD_OUT_MATERIALS = tuple(param("materials.held_out"))
HELD_OUT_CELLS = ("r1c1",)
OUT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "m0"


class _FlippedOracle(SynthOracle):
    """Sabotage: right magnitudes, wrong direction. The benchmark must catch it."""

    model_id = "sabotage_flipped_markers"
    role = "reference"

    def predict(self, query):
        pred = super().predict(query)
        return Prediction(-pred.marker_disp_m, pred.force_n, pred.depth_m)


def _row(split, model_id):
    return next(r for r in split["results"] if r["model_id"] == model_id)


def run(*, presses_per_material=param("plane.presses_per_material"), strokes_per_material=param("plane.strokes_per_material"), seed=param("plane.seed"), write=True) -> dict:
    config = SynthConfig()
    episodes = make_dataset(seed=seed, presses_per_material=presses_per_material,
                            strokes_per_material=strokes_per_material, config=config)
    splits = {
        "heldout_material": split_by_material(episodes, HELD_OUT_MATERIALS),
        "heldout_location": split_by_tag(episodes, "location_cell", HELD_OUT_CELLS),
    }
    factories = [ZeroModel, HertzHalfSpaceBaseline, KNNModel, SynthOracle]
    report = benchmark(factories, splits)

    material_split = report["splits"]["heldout_material"]
    oracle = _row(material_split, SynthOracle.model_id)
    zero_rows = {name: _row(s, ZeroModel.model_id) for name, s in report["splits"].items()}
    others_beat_zero = all(
        r["marker_rmse_contact_mm"] < zero_rows[name]["marker_rmse_contact_mm"]
        and r["fz_rmse_n"] < zero_rows[name]["fz_rmse_n"]
        for name, s in report["splits"].items() for r in s["results"] if r["role"] != "reference"
    )
    sabotage = evaluate(_FlippedOracle(), *splits["heldout_material"])
    train_m, test_m = splits["heldout_material"]
    train_l, test_l = splits["heldout_location"]
    gates = {
        "oracle_at_noise_floor": (oracle["marker_rmse_mm"] <= param("validation.noise_margin") * config.marker_noise_m * 1e3
                                  and oracle["fz_rmse_n"] <= param("validation.noise_margin") * config.force_noise_n),
        "zero_is_worst": others_beat_zero,
        "sabotage_detected": sabotage["marker_rel_rmse_contact"] > param("validation.sabotage_ratio"),
        "splits_disjoint": (
            not {e.material.material_id for e in train_m} & {e.material.material_id for e in test_m}
            and not {e.tags["location_cell"] for e in train_l} & {e.tags["location_cell"] for e in test_l}),
        "labelled_synthetic": report["evidence_class"] == "pipeline_check_only",
    }
    report["m0_gates"] = gates
    report["m0_passed"] = all(gates.values())
    report["sabotage"] = sabotage
    report["synth_config"] = config.__dict__
    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return report


def _fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def main() -> int:
    report = run()
    print(f"evidence_class = {report['evidence_class']}   (synthetic: pipeline check only)")
    for name, split in report["splits"].items():
        print(f"\n[{name}]  train {split['train_episodes']} / test {split['test_episodes']} episodes")
        print(f"  {'model':38s} {'marker mm':>10s} {'rel(contact)':>12s} {'Fz N':>8s} "
              f"{'Ft N':>8s} {'depth mm':>9s} {'ms/frame':>9s}")
        for r in split["results"]:
            print(f"  {r['model_id']:38s} {_fmt(r['marker_rmse_mm']):>10s} "
                  f"{_fmt(r['marker_rel_rmse_contact'], 3):>12s} {_fmt(r['fz_rmse_n'], 3):>8s} "
                  f"{_fmt(r['ft_rmse_n'], 3):>8s} {_fmt(r['depth_rmse_mm']):>9s} "
                  f"{_fmt(r['inference_ms_per_frame'], 3):>9s}")
    print("\nM0 gates:")
    for name, ok in report["m0_gates"].items():
        print(f"  {name:24s} {'true' if ok else 'FALSE'}")
    print(f"m0_passed = {str(report['m0_passed']).lower()}")
    return 0 if report["m0_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
