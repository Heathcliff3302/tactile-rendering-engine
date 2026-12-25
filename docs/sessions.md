# Importing an offline press session

[Interfaces](interfaces.md) · [Usage](usage.md) · [Importer](../tre_session/)

Use `tre-session/1` to bring a vertical press into the engine. A session joins actual motion to independently observed force and optional point displacements. The importer checks the records, identifies a stationary contact and preserves the original sampling times. It performs no fitting and makes no claim about measurement accuracy.

## Run the importer

Keep the session and its results outside the checkout. Set the two path variables to the manifest file and a new output directory.

```sh
python -m tre_session "$MANIFEST_PATH" --out "$NEW_DIR"
```

Import works without an experiment profile. Success writes `aligned.npz` and `report.json` and prints the report. An ineligible hold is a valid import. Check `eligible_hold` before using the interval. Malformed input or an existing destination produces a nonzero exit status. Only consume a completed directory through `load_session`.

```python
from tre_session import load_session

report, arrays = load_session(output_directory)
print(report["eligible_hold"], report["warnings"], report["coverage"])
t = arrays["t_s"]
fz = arrays["fz_n"]
valid = arrays["pair_valid"]
```

Keep the full time axis and masks when scoring. Removing an invalid sample can create an apparent continuous trace across a gap.

## Prepare the input directory

Store `manifest.json`, `pose.csv`, `force.csv` and, when declared, `points.csv` together as ordinary UTF-8 files. Each CSV needs at least one data row. Use the following exact headers in the indicated column order.

| File | Header |
| --- | --- |
| `pose.csv` | `t_s,x_m,y_m,z_m,qw,qx,qy,qz,valid` |
| `force.csv` | `t_s,fx_n,fy_n,fz_n,valid` |
| `points.csv` | `t_s,point_id,dx_m,dy_m,observed,reference_id` |

Convert positions and forces into the common world frame before export. Use metres, seconds and newtons. The world z axis points up. For a downward press, positive axial force on the fingertip indicates compression.

* **Pose** records the actual body origin and a scalar-first unit quaternion rotating body coordinates into world coordinates. Commands alone cannot establish the motion.
* **Force** comes from an independent instrument or a separate synthetic observation. Apply the independently determined tare upstream. The importer preserves signed readings, including negative ones. It neither estimates a zero from the session nor derives force from motion, image data or a prediction. For axial-only samples, leave both lateral fields empty.
* **Points** give directly observed planar displacement in metres relative to the identified reference. Use a positive integer or a nonempty string for each point ID. Keep the same textual spelling across frames. Identify every observed reference. Mark lost points unobserved, including points estimated solely by tracking or reconstruction. A new reference starts a new displacement track.

Use `1` for valid or observed and `0` otherwise. Missing measurement cells may be empty on invalid rows. Preserve timestamps and point IDs. Supply only finite numeric values in populated measurement cells. Each pose and force stream has strictly increasing native timestamps. Point rows have nondecreasing native timestamps with at most one row for each time and point ID.

### Manifest

Supply one JSON object. Duplicate keys and non-finite numbers are invalid. All fields in the table are required.

| Field | Meaning |
| --- | --- |
| `schema` | Literal `tre-session/1` |
| `session_id`, `program_id` | Nonempty text identifying the acquisition and the prescribed motion |
| `source` | `synthetic` or `measured` |
| `local_use_confirmed` | Boolean true confirming the intended local use is permitted |
| `actual_pose` | Boolean true confirming that the motion is the actual trajectory |
| `independent_force` | Boolean true confirming independent, zero-corrected force |
| `has_points` | Boolean indicating whether `points.csv` is present |
| `clocks` | An object with entries `pose`, `force` and `points`. Each entry contains positive numeric `scale`, finite numeric `offset_s` and nonempty text `basis` describing how alignment was established |
| `max_gap_s` | An object with a positive upper bound in common seconds for each of `pose`, `force` and `points` |
| `hold` | An object with positive `velocity_mps`, `drift_m`, `min_s` and finite `contact_z_m`, the body z coordinate at first contact |

Include all three clock and gap entries for a force-only session. Record the basis for the unused point clock explicitly. Choose clock mappings from independent timing evidence before inspecting model errors. The importer checks the declarations and numerical consistency. The operator remains responsible for calibration, provenance and permission.

Each CSV uses native seconds. The importer maps each stream exactly once with `common_s = scale * t_s + offset_s`. All subsequent times and duration limits use this common clock. A mapping that collapses distinct timestamps is invalid.

## Interpret the arrays

`aligned.npz` contains numeric, Boolean and Unicode arrays readable with `allow_pickle=False`. Missing numeric measurements are `NaN`. Segment zero means unavailable. Positive segment IDs identify uninterrupted runs within the corresponding stream. Invalid rows or an interval longer than the declared gap end a segment.

| Sampling axis | Fields |
| --- | --- |
| Original pose samples | `pose_clock_s` in native seconds, `pose_t_s` in common seconds, `pose_pos_m` with three columns, `pose_quat_wxyz` with four, `pose_raw_valid`, `pose_raw_segment` |
| Independent force samples | `force_clock_s` in native seconds, `t_s` in common seconds, `fx_n`, `fy_n`, `fz_n`, `force_valid`, `lateral_valid`, `force_segment` |
| Pose at force times | `pos_m`, `quat_wxyz`, `pose_valid`, `pose_segment`, `pair_valid`, `pair_segment` |
| Original point rows, when present | `point_clock_s` in native seconds, `point_t_s` in common seconds, `point_id`, `reference_id`, two-column `point_disp_m`, `point_observed`, `point_segment` |
| Pose at point times | `point_pos_m`, `point_quat_wxyz`, `point_pose_segment`, `point_pair_valid`, `point_pair_segment` |

The importer interpolates position linearly and orientation along the shortest rotation within a continuous pose segment. It never extrapolates. Force and point readings retain their original sampling rows. `pair_valid` requires both valid axial force and supported pose. `point_pair_valid` requires direct observation and supported pose. Paired segments also break at pose discontinuities.

Each point track breaks on a reference change, an unobserved row, an omitted ID in a supplied frame or an excessive time gap. When a whole frame is absent, only the elapsed time can reveal the gap. Encode known missing frames explicitly if they could otherwise fall within the gap limit.

## Read the hold and coverage

The importer uses consecutive original pose samples below `contact_z_m`. It looks for the first continuous run with translational speed at or below `velocity_mps`, duration at least `min_s` and maximum Euclidean displacement from the run's first position at or below `drift_m`. These criteria assume a vertical press at fixed orientation.

Valid force and pose pairs in a single segment must bracket the entire run. A gap disqualifies the interval without moving its start to a later force sample. Force amplitude and point visibility play no role in selecting the motion interval. `hold_start_s` and `hold_end_s` are absolute common seconds, both null when ineligible.

Since v0.1.3 a run that fails this bracket is still eligible when the rig measured pose only while stationary. Every force sample within the run must then be paired within one pair segment, and these samples must span at least `min_s` less twice the force gap limit. The interval stays the pose run and is never widened or interpolated across a gap. The run is refused when stationary contact at the same position resumes across a pose break at either end, which indicates an interrupted hold. Inputs that satisfied the earlier bracket keep identical outputs.

Known limitation, kept for identical outputs and scheduled for v0.1.4: when force samples coincide exactly with the pose samples at both run ends, the earlier bracket accepts a run that ends at a pose break although stationary contact continues afterwards. Independently clocked force and pose streams rarely produce exact coincidences. A strict expected-failure test records the case.

`coverage` counts valid samples and supplied rows for raw motion, axial and lateral force, aligned pose and paired observations. For point data, `point_grid` also counts missing rows against all supplied frame times crossed with all point IDs seen in the session. This denominator cannot detect a point never listed anywhere. Eligible holds include paired coverage within the interval. A fraction with no supplied rows is null. Inspect `warnings` for discontinuities and missing support.

The report records the input file SHA-256 digests, source, identifiers, declarations, clocks, gap and hold policy. `load_session` checks the report digest and the archive digest before exposing arrays. These checks detect accidental edits. Retain the source files and trusted report separately for an audit.

## Replay motion without observation labels

`pose_segments(output_directory)` yields a segment ID, unresampled common timestamps, body positions and quaternions. It reads only motion arrays. Configure `TRE_PROFILE` as described in [Usage](usage.md) for geometry replay. Choose the object, grid and fingertip that match the intended scene. This example uses the configured plane.

```python
from pathlib import Path
from contact_field.objects import HalfSpace
from contact_field.run import default_grid
from tre_session import replay_segments
from world.fingertip import FingertipModel

root = Path(external_replay_directory)
root.mkdir(parents=True, exist_ok=False)
records = replay_segments(output_directory, obj=HalfSpace(),
                          grid=default_grid(), fingertip=FingertipModel())
for number, world, field in records:
    destination = root / str(number)
    destination.mkdir()
    world.save(destination)
    field.save(destination)
```

Layer 1 derives velocity independently in each segment. Singleton segments lack velocity support and are skipped with an import warning. Incompatible geometry that produces fixture interference raises an error. Layer 2 computes contact fields on those same timestamps. Use the resulting motion and geometry with an independently supplied material for the prediction query. Keep force, point observations, eligibility and scoring masks in the evaluator. The planar displacements have no implied mapping to the engine's pixel marker layout.
