# Synthetic calibration rehearsal

Run from the installed environment or the repository root. The operator supplies a synthetic plan and its hold policy outside the checkout. Use fresh external directories for each command. No instrument profile or recorded session is used.

```sh
python -B -m tre_s3 "$PLAN" --out "$NEW_PREFLIGHT" --preflight
python -B -m tre_s3 "$PLAN" --out "$NEW_RUN"
python -B -m pytest -q tests/test_s3.py tests/test_s3_transfer.py
```

Preflight writes the schedule only. The full command freezes a new schedule, validates the pilot and controls, seals the synthetic inputs, evaluates development configurations and records the selection before a single blind batch. A nonzero status can indicate a completed run that failed acceptance. Inspect `report.json`, `controls.json` and `lock.json`. After disclosure, reuse a schedule only for regression.

## Operator inputs

The UTF-8 JSON plan has schema `tre-s3/1` and source `synthetic`. Paths are resolved relative to the plan. Keep plans, run folders, fitted parameters and evidence outside the checkout.

| Key | Contents |
| --- | --- |
| policy, seed | Relative path to a tre_hold policy and an integer generator seed |
| design | Maps positions_m, depths_m, speeds_mps keyed by anonymous level names. Include holds_s, replicas, held_position, held_speed, development and challenge family triples, and expected family, program, rigid and challenge counts |
| geometry | Local parabolic radius_m, support_m for its position dependence, indentation limit_m and planar points_m |
| solver | Clock tick_s, approach_s, substeps, rings, rays, spatial kernel_m and gain |
| finger, cards | Hidden equilibrium_pa_m plus two branches_pa_m and tau_s per synthetic body. The rigid case uses no object law |
| pairs | Ordered D3 and D8 card pairs for timing and amplitude |
| pilot | Independent position_m, depth_m, speed_mps and hold_s |
| sensors | Force and point strides, phases, affine clocks, noise scales and drop probabilities. Include the delay, backoff and drift controls |
| fit | Candidate width_m, cap_fraction and per-method lists of time-scale proposals |
| criteria | Motion stability, numerical tolerances, minimum success rate, normalization limits, simple-model preference, tie and repetition tolerances, worker timeout, repetitions and configuration budget |

## Boundaries and interpretation

The evaluator integrates two viscoelastic bodies in series at each annular cell. Pressure is integrated over area once. A spatial kernel maps finger deformation to abstract two-component marker displacement, including points outside contact. The assembly is synthetic and spatially varying. It supports a single axial ramp, plateau and return with no repeated contact. Compression acts along world +z in N. Under this axial convention the normal and axial directions coincide. Displacement is in metres in the fixed plane. There is no camera or hardware claim.

The worker runs a copied estimator in a separate directory. Its numeric query consists of time, signed indentation, offset, local radius, point coordinates and prior material descriptors. The training call alone receives noisy samples, aligned indices and masks. A file access guard runs after imports. This is accidental-access protection for reviewed local code. Offline replay receives complete input arrays and checks causality by changing or truncating suffixes. It does not measure online end-to-end latency. Reported timing is microseconds per frame amortized over each trajectory.

The rigid training group sets both denominators from contact signal RMS. Independent force and point masks apply at their own aligned ticks. Point errors use vector length. Per-program replicas collapse before equal weighting of families. Hold scoring uses clean force ticks and the pose-defined interval. Noisy coverage is reported separately. A missing reference and a dropped prediction have separate outcomes. Inspect per-program errors, weak ratios, strong-pair failures and unmatched endpoints separately.

The initial protocol compares zero, Hertz with static displacement, single-memory and bounded residual candidates. Its material descriptor reduces the two branches to total strength and their weighted time scale. A missing experience-qualified winner allows a diagnostic blind run of the dual-channel winner. The report keeps that decision separate from hold support. Raw arrays, derived scores and synthetic parameters remain in the private output directory. The registration, seal, development tables, selection lock and prediction digest bind the stages.

## Selecting the protocol

Omit both `protocol` and `fit.transfer` to replay the initial protocol. A previous selection among tied configurations can vary with machine latency. For an exact historical comparison use the saved selection lock and prediction digest.

For a fresh experiment use `protocol` set to `transfer-v2`. Add `pilot.extra_speed_mps` and `fit.transfer` with two disjoint positive `tau_bounds_s` intervals in slow, fast order, a positive `max_iterations` and solver `tolerance`. Each R configuration gives two initial time scales in that order. Use the same card schema as before. The public material descriptors now include both independently specified object branches and the equilibrium modulus. They exclude the finger law and all fitted targets.

In this protocol R estimates two decay times exclusively from noisy rigid training ramps and their holds. A bounded variable-projection fit eliminates the static scale and constrains nonnegative transient gains by the registered fraction. Independent single-replica fits diagnose instability. For compliant cards, P and R solve the aggregate series transfer by diagonalizing its passive state matrix. Each mode integrates piecewise-linear changes in total indentation volume. The point model uses a smoothed source with the inferred finger share. This aggregate approximation omits individual cell detachment, so inspect the release phase even when the holds pass.

The pilot checks both loading rates before the experiment. A development candidate must satisfy the dual-channel gate, prefix and repeatability tests, all rigid and material holds, and both strong contrast classes. Timing is independently binding. Exchanging dynamic properties must reverse the development contrasts. Disabling them must break attribution. If no candidate qualifies, the run records a development failure and sends no blind queries.

## Reading a run

* `registration.json` records the source digests, access contract, protocol and extrapolation flag. `schedule.json` maps each short and long action, material and noise replica to a shared family.
* `controls.json` records the analytical step, force balance, grid refinement, motion, clock and counterexample checks. `seal.json` binds the hidden arrays, observations, plan and policy.
* `development/methods.json` contains each method's phase errors and selection criteria. `lock.json` distinguishes the dual-only choice from the experience-qualified choice. Latency breaks near ties after the simplicity rule.
* `prediction.json` binds a single prediction archive to its lock. `report.json` separates the position, speed and joint blocks. Each includes the rigid gate and material checks, the masked vector and force errors, and the independently vetoed timing tests.
* `private/scores.json` carries per-trajectory details. The force reference in the dedicated hold test is clean synthetic truth. The separate noisy eligibility count includes only complete, valid intervals. Noise replicas do not increase the number of independent contrasts.

Keep every disclosed run intact. Reserve new positions, depths, rates and noise draws for a future blind claim. This experiment addresses synthetic forward prediction with prior object descriptors. It does not establish sensor accuracy, causal material identification from a single observed pressing, or streaming latency.
