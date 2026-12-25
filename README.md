# tactile-rendering-engine

Press a virtual surface, hold still, then slide across it. What changes when the material changes? Which changes should a feedback device reproduce?

`tactile-rendering-engine` follows a touch from prescribed motion through contact geometry to a predicted force and a field of marker displacements. The aim is to separate the effects of motion, geometry and material response before choosing what a device should render.

**v0.1.3** accepts presses from rigs that measure position only while stationary: a hold bounded by measured pose and an explicit hold-only calibration that reports loading-history models as not evaluable. **v0.1.2** added an independent synthetic rehearsal, a time-sensitive hold score and an offline route from instrumented presses to local model comparison. The original offline engine and evaluation pipeline remain available. Experiments use external operator inputs. No profile, measurements or reference scores ship with the source. Physical transfer, feedback delivery and perceptual fidelity remain open.

[Status](#status) · [Project lineage](#project-lineage) · [Pipeline](#pipeline) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Repository structure](#repository-structure) · [Roadmap](#roadmap)

## Status

| Area | In this baseline | What remains open |
| --- | --- | --- |
| World state | Prescribed presses and strokes, timestamped pose replay, procedural geometry | Agreement with independently observed motion |
| Contact detection | Plane and sphere contacts, local bases, footprints, motion states and replay checks | Sensitivity to alignment and incomplete views |
| Material response | Analytic reference, force correction and a low-rank marker correction for strokes | Model choice and transfer to unseen material families |
| Evaluation | Grouped splits, fault injection, per-action errors, source and input identity checks, independent timing veto | Physical measurements on held-out actions |
| Calibration | Clock alignment, direct observation masks, fitting and label-free motion replay for axial presses | Instrument-specific uncertainty, geometry transfer and material attribution |
| Tactile targets and actuation | Design and interface documentation | Target selection, device mapping, measured feedback and human evaluation |

## Project lineage

- [Phase 1 · isaacsim-rigid-contact-pipeline](https://github.com/Heathcliff3302/isaacsim-rigid-contact-pipeline) established a rigid-contact reference in Isaac Sim and a way to record and replay interactions.
- [Phase 2 · tactile-render-stack](https://github.com/Heathcliff3302/tactile-render-stack) moved rigid contact into a CPU pipeline and connected five layers through explicit contracts.
- **Phase 3 · tactile-rendering-engine** keeps that architecture and asks which observable features of a material response matter for rendering. The first source release covers the offline path through the material response layer. Sensing and feedback devices can be evaluated separately.

## Pipeline

```mermaid
flowchart LR
    W[World state] --> C[Contact field]
    C --> Q[Motion and contact query]
    A[Material description] --> Q
    Q --> R[Material response]
    R --> P[Predicted touch]
    P --> E[Response comparison]
    O[Observed touch] --> E
    P -.-> T[Tactile target]
    T -.-> D[Device command]
    D -.-> F[Measured feedback]
    F -.-> V[Delivery comparison]
    T -.-> V
```

Solid arrows show the offline experiment. Dashed arrows show the planned feedback path. A prescribed motion stays fixed during replay. The evaluator holds the observed response separately so that a model cannot read the answer from its query.

See [Architecture](docs/architecture.md) for layer responsibilities and [Interfaces](docs/interfaces.md) for units, frames and missing values.

## Quick start

Use a clean checkout and a Python virtual environment. The following commands inspect the source and exercise the configuration boundary without an experiment profile.

```bash
git clone https://github.com/Heathcliff3302/tactile-rendering-engine.git
cd tactile-rendering-engine
git switch --detach v0.1.3
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python tools/check_profile.py --keys --tests
python tools/reproduce.py --plan
python -m pytest -q tests/test_profile.py
python -m pytest -q tests/test_hold.py tests/test_calibrate.py tests/test_s3.py
```

### Investigate a held press

Use the [synthetic rehearsal](docs/rehearsal.md) to test whether a candidate preserves the timing of a force drop when the loading speed changes. The [hold scorer](docs/hold-calibration.md) evaluates the early level, remaining force, drop and time profile separately.

For a bench experiment, start with [session import](docs/sessions.md). Inspect continuity and the measured motion before [fitting a local response](docs/hold-calibration.md#fit-and-evaluate). These commands use explicit files and work without a scene profile. The optional geometry replay still requires a compatible scene.

### Run with a local profile

Set `TRE_PROFILE` to the absolute path of a compatible JSON file **outside the checkout**. Read the [profile and usage guide](docs/usage.md) before starting. The engine rejects a missing profile. The key inventory describes dependencies and does not generate a scene.

```powershell
$env:TRE_PROFILE = (Resolve-Path $ProfileFile).Path
```

```bash
export TRE_PROFILE="$PROFILE_FILE"
```

Use the commands for your shell after assigning the path variable. Then check the profile and run a press and a stroke.

```bash
python tools/check_profile.py --tests
python -m benchmark.check_scene
python tools/verify_light.py
```

The smoke check verifies replay, strict episode loading and rejection of a modified record. The isolation check repeats it from a temporary copy and verifies failure when the profile is removed. Neither requires a display. For an interactive view, install `python -m pip install -e ".[viz]"` and run `python -m contact_field.view`.

## Reproduction

Use a clean working copy for each full run. The runner refuses to replace existing results.

```bash
git rev-parse HEAD
python tools/reproduce.py
python -m pytest -q -rs
python tools/s2r3_replay.py
```

Keep the commit ID with the generated matrix manifest, selection record and score report. Compare results only after checking that the input profile, action split and scoring revision agree. The historical control intentionally fails the unloading and stroke checks. The runner verifies those failures separately from the final candidate.

Read the [evaluation protocol](docs/evaluation.md) to trace an error back to the contact record, distinguish a failing control from a broken run, and compare loading, holding, release and sliding.

## Repository structure

| Directory | Responsibility |
| --- | --- |
| [tre_config](tre_config/) | Explicit external profile loading and change detection |
| [tre_hold](tre_hold/) | Time-weighted hold metrics and analytical counterexamples |
| [tre_s3](tre_s3/) | Independent synthetic calibration, controls and blind evaluation |
| [tre_session](tre_session/) | Offline measurement import, validation and pose replay |
| [tre_calibrate](tre_calibrate/) | Local response diagnostics and motion-only predictions |
| [world](world/) | Procedural geometry, MuJoCo motion, clocks and pose streams |
| [contact_field](contact_field/) | Surface sampling, contact geometry, kinematics, replay and visualization |
| [episode_contract](episode_contract/) | Material descriptions, contact summaries, model queries and response records |
| [synth](synth/) | Synthetic contact response, trajectory generation and observation noise |
| [forward_models](forward_models/) | Analytic references and learned predictors |
| [benchmark](benchmark/) | Data identity, grouped splits, ablations, metrics and acceptance checks |
| [experiments](experiments/) | Material sensitivity entry point and local output directory |
| [tools](tools/) | Reproduction, model selection, scoring, diagnostics and replay |
| [tests](tests/) | Contract, geometry, model and configuration regression tests |
| [docs](docs/) | Architecture, interfaces, experiment design and evaluation |

## Roadmap

- Compare repeated physical presses against virtual replay on a common clock and in a shared frame.
- Test material identification on held-out trajectories. Keep timing and geometry errors visible during fitting.
- Select device-independent targets that preserve material differences across directions and speeds.
- Measure delivered feedback separately from the requested effect, then evaluate what people can distinguish.

The [v0.1.0 tag](https://github.com/Heathcliff3302/tactile-rendering-engine/tree/v0.1.0) preserves the original architecture and interface documentation.
