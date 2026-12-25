# From an axial press to a testable force drop

[Session format](sessions.md) · [Synthetic rehearsal](rehearsal.md) · [Scoring code](../tre_hold/score.py)

During a position hold, two surfaces can produce the same initial and final reaction while relaxing at different rates. Absolute level, drop and time profile are independent requirements. Keep the motion, reference measurements and prediction on one validated clock. Define the start from motion alone.

## Freeze a scoring policy

Keep the policy in an external UTF-8 JSON object. Supply every field explicitly.

| Field | Meaning |
| --- | --- |
| `windows` | Four ordered pairs of start and end seconds relative to the start of the hold, beginning at zero. The windows measure early, middle, late and extended levels. |
| `min_difference_n` | The smallest force contrast the experiment is intended to retain |
| `max_gap_s` | Largest supported gap between adjacent reference samples |
| `signal_floor_n` | Minimum reliable denominator for ratios |
| `version` | Identifier for this frozen policy |

Run `python -m tre_hold "$POLICY"` to exercise ideal, static, scaled, offset, swapped, distorted and incomplete curves. These counterexamples use mathematical signals. Check the measurement floor, motion drift and timing uncertainty independently before applying a policy to observations.

The scorer integrates the piecewise linear trace in time. E, M and L are the first three averages. D3 = E − M, D8 = E − L and D18 = E − the fourth average when supported. The labels identify windows in the policy. R = D8/E and Q = D3/D8 are undefined near their respective floors. A missing predicted ratio with a defined reference is flagged.

The single-trace budget is a quarter of the requested contrast. This leaves half of the minimum contrast when two errors point in opposite directions. Errors in E, L, each supported drop, and the RMS error of the relative drop curve can independently veto a prediction. Evaluate the relative curve from the start through the third window and again over any supported tail up to the last window. Report the absolute force RMS separately. A good endpoint or contact average cannot cancel an incorrect time profile.

For `pair_verdict`, a timing pair must agree in early and late levels within the budget. The reference gap after subtracting the pair uncertainty must reach the requested contrast. A qualifying prediction must keep the sign, at least half the reference gap and the single-trace budgets. The optional single uncertainty is added to the compared drop error. Insufficient support and failed predictions have separate outcomes. Real uncertainty analysis remains an operator responsibility.

## Fit and evaluate

Start by importing the fitting recordings with `tre_session`. Prepare an external plan before examining holdout responses. Paths resolve relative to the plan. Assign all records sharing an experimental prefix or replicate family to the same split.

| Plan field | Required contents |
| --- | --- |
| `schema`, `source` | `tre-calibration/1` and one of `synthetic` or `measured` |
| `setup`, `policy` | A fixed geometry and mounting identifier, and a path to the scoring policy |
| `times_s` | Nonempty, strictly increasing positive relaxation scales. These also bound the dwell search. A single entry fixes its scale. |
| `registered_points` | Boolean. Enable point regressions only when IDs, axes and unloaded displacement origins correspond across presses. |
| `records` | Array of objects with `directory` pointing to one aligned session, a `family` ID and `split` set to `fit` or `holdout`. Optional `block` identifies the evaluation group. |
| `spectrum` | Optional rigid reference with fixed effective `radius_m`, positive `cap_fraction`, two disjoint `tau_bounds_s` intervals in slow, fast order and two interior starting values in `initial_s`. |

```sh
python -m tre_calibrate fit "$PLAN" --out "$FIT_DIR"
# Import the assigned holdout sessions after freezing the fit.
python -m tre_calibrate assess "$PLAN" --model "$FIT_DIR/model.json" --out "$ASSESS_DIR"
python -m tre_calibrate replay "$MOTION" --model "$FIT_DIR/model.json" --out "$PREDICT_DIR"
```

Use fresh directories outside the source tree. The fit reads fitting observations only. The assessor verifies the method, plan, policy and model identities. It rejects duplicate measurements or program identities and mixed sources. Keep the raw manifest, future holdout identities, transforms, registration evidence and blind-run log under independent local control. A checksum can detect changes but cannot establish provenance or enforce one-time access by itself.

### What the models predict

The setting is one unloaded approach, vertical compression against a stationary reference, hold and release. The relative contact depth is the registered contact height minus measured world z. Validate fixture rigidity, approach axis, sign and support before fitting. A full, uninterrupted pose history and one eligible hold are required unless the plan declares `"pose_history": "hold_only"`.

With `hold_only`, introduced in v0.1.3 for rigs that read position only while stationary, each record still needs one eligible hold and measured unloaded poses before and after contact. Fitting and assessment use measured pose rows only. Invalid rows, including motion estimates, never enter a design matrix or a record identity. Dwell is fitted on paired hold samples. Static is fitted on paired hold samples only and has no loading-curve support. Memory, spectrum and point regressions depend on the loading history and are reported as not evaluable instead of scored. Hold windows keep their time zero at `hold_start_s`, the first measured stationary pose. Force samples just outside the hold are valid independent readings without measured pose. The assessor inserts one observed point at `hold_start_s` and one at `hold_end_s` by linear interpolation between the two real force samples that straddle each time, and evaluates the prediction there from the pose grid. Nothing is extrapolated and `tre_hold` is unchanged. Each record reports `score_interval_s`, `score_offset_s` (first paired sample minus `hold_start_s`) and `score_end_offset_s`. An offset above 1.5 median force periods, an invalid straddling sample or an unpaired sample inside the hold makes the hold not evaluable. The inserted start point carries the stop overshoot by interpolation only, so compare drops between materials only when their offsets are similar. A `hold_only` plan with `spectrum` or registered points is refused. A plan without the declaration refuses such records.

Known limitation of the hold detector, see the [changelog](changelog.md): when force samples coincide exactly with pose samples at both ends of a run, a run that ends at a pose break while stationary contact continues is accepted. Stop-and-read captures do not trigger it in practice because force and pose come from independent, unsynchronized sampling clocks. A measured press with a different contact normal or changing effective radius needs a separate geometric model.

- **Static** fits compressive force to positive depth raised to the Hertz exponent.
- **Memory** adds nonnegative exponentially decaying responses to increments of that coordinate. Each update integrates a linear input over the actual time step.
- **Dwell** estimates one effective relaxation after loading stops, using only fitting holds. Renewed loading restarts the clock. Inspect the loading and release residuals separately.
- **Spectrum** estimates the rigid two-mode response used in the independent rehearsal from the local loading and holding observations. It uses the volume coordinate π R d² and bounds the sum of dynamic gains relative to static stiffness. The local optimizer supports uneven clocks, independently sampled force and equal weighting per press. The new fit does not inherit synthetic coefficients. Check inactive modes, bound hits, capped solutions, conditioning and Jacobian rank before interpreting either time scale.

For corresponding points, static, memory and optional spectrum regressions estimate each registered two-component displacement from the respective basis. A change of origin within a point track excludes its shared regression. The point model is local to the supplied registration. Model-specific scored counts accompany each comparison. A missing channel supplies no evidence.

### Inspect the evidence

Open `assessment.json` and the matching `trace-*.npz`. The report includes coverage, hold vetoes, per-phase contact errors, peak error, empirical absolute residual quantiles, signed work on adjacent supported contact intervals and offline timing. The trace contains common force timestamps, observed and predicted force, their reference mask, the original depth trajectory, hold boundaries and optional point arrays. Check all assigned programs and report missing measurements separately. Errors in new sessions and new positions need separate denominators. A successful command means that a diagnostic was recorded.

For motion-only replay, supply an NPZ with exactly `t_s`, `depth_m` and a scalar string `setup` matching the fit. Use finite vectors, increasing time, unloaded initial depth and one press within the fitted maximum depth. `prediction.npz` contains the memory prediction as `fz_n`, the dwell prediction as `dwell_n` and, if enabled, `spectrum_n`. Predictions are local to that setup. The caller must verify the remaining motion envelope and uncertainty. No step publishes a model, authorizes transfer or makes a perceptual claim.
