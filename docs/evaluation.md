# Reproducing and comparing the baseline

[Overview](../README.md) · [Interfaces](interfaces.md) · [Usage](usage.md)

The offline benchmark asks whether a model uses the contact history and material description, whether deliberately faulty predictions are detected, and how predictions differ across actions. The generator and predictors share assumptions. Passing these checks establishes consistency within a synthetic experiment.

## Keep a traceable run

Use a clean checkout for each experiment. Record the commit from `git rev-parse HEAD` and confirm that `git status --short` is empty. Keep the external profile, dependency versions and generated artifacts together outside version control. Review the execution order with `python tools/reproduce.py --plan` before running `python tools/reproduce.py`.

| Local artifact under `experiments/` | What to check |
| --- | --- |
| `m0/report.json` | Planar reference, noise floor, split separation and deliberately broken predictor |
| `layer3/inputs.json` | Method, profile digest, runtime, units, motions, material cards and episode order |
| `layer3/matrix.json` | Sealed inventory of contact records and episode arrays |
| `s2/preflight.json` | Motion validity, replay agreement and contact geometry |
| `layer3/g6_report.json` | Material perturbations, sensitivity by phase and ablations |
| `s2-r3/development.json` | Training folds, candidate comparisons, selected feature family and matrix identity |
| `layer3/m0prime_report.json` | Historical R2 control |
| `s2-r3/m0prime_report.json` | R3 predictions, error summaries, control outcomes and gate decisions |
| `s2-r3/score.json` | Independent consistency checks across the reports |
| `s2-r3/g11-breakdown.json` | Stroke errors grouped by material |

The [matrix verifier](../benchmark/provenance.py) binds the method, profile digest and input records. The [scorer](../tools/s2r3_score.py) and [audit](../tools/s2r3_audit.py) require the development choice to identify the same matrix. Test-only expectations are excluded from the experiment digest. Preserve the full local profile for independent test replay.

## Follow one result back to its inputs

- Locate the episode in the report or the stroke breakdown. Match its identifier to the ordered inventory in the matrix manifest.
- Load that episode with `EpisodeV2.load`. The loader verifies the identity of the upstream contact field and checks that the episode agrees on time, poses and feature availability.
- Send `episode.query()` to the predictor. Keep `episode.out` with the evaluator. Compare the normal force in the contact basis and marker motion at matching reference positions.
- For a different result, compare the source revision, profile digest, matrix identity, selected feature family and scoring revision before interpreting a model change. Rebuild from a clean checkout when inputs change.

## Read the controls

| Check | Interpretation |
| --- | --- |
| G1–G5 | The oracle follows the configured noise floor, a zero predictor performs poorly, splits are disjoint, observations are labelled and a modified upstream record is rejected |
| G6 | Material changes are visible on declared motion intervals. Weak effects and joint sensitivity are reported separately |
| G7–G8 | Shuffling contact information or material memory changes the response. Deliberately insensitive models expose a broken check |
| G9 | A release-only fault must be visible relative to both the clean reference and pooled error |
| G10 | Computed contract digests agree with the expected digests supplied separately |
| G11–G12 | The stroke correction improves the intended action and stays inactive during a press. Ablations check whether the comparison can detect a broken correction |

The historical R2 control applies the release perturbation to an analytic model. The perturbation can cancel an existing unloading bias. R3 therefore keeps that control and also tests the intervention on a clean synthetic prediction. The unmodified reference provides a negative control. The generator output is withheld from the fitted predictor.

The runner expects the historical control to miss G9 and G11. It treats a crash, missing report or different failure set as an error. These expectations belong to the baseline protocol. A different profile may give different outcomes. Preserve those differences when comparing experiments.

## Recheck a completed run

```bash
python tools/s2r3_audit.py
python tools/s2r3_replay.py
python tools/s2_g9_bias.py
python tools/s2_slices.py
python tools/s2r3_slices.py
```

The replay refits and compares the stable parts of the final report without overwriting it. Elapsed time and its dependent digest are excluded. The last three commands produce local diagnostics for unloading and the historical and current stroke models. Use `python tools/example_trace.py` to render the configured episode locally.

## Limits

Report pressing, holding, release and sliding separately. Check coverage alongside error. A pooled score can improve while an individual phase gets worse. The benchmark scores material holdout and checks separation of motion-based splits. The development history includes inspection of the held-out materials, so a new independent evaluation is needed for a claim of generalization.

A trajectory-level contact statistic makes this an offline comparison. Geometry timing excludes fitting, communication, actuation and perception.
