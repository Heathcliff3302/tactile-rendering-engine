# Changelog

## v0.1.3

### Changed

- `tre_session`: hold support. A stationary run that fails the v0.1.2 bracket rule (paired force samples on both sides of the run) is now eligible when every force sample inside the run is paired within one pair segment spanning at least `min_s` less twice the force gap limit. The returned interval is unchanged: the measured stationary pose run. Reason: a stop-and-read rig records pose only while stationary, so its measured segment starts and ends with the hold and the v0.1.2 bracket could never be met. A run is refused when stationary contact at the same position resumes across a pose break at either end. Inputs accepted by v0.1.2 produce identical outputs.
- `tre_calibrate`: opt-in `"pose_history": "hold_only"` plan key. Uses measured pose rows only, fits dwell and static on paired hold samples, and records memory, spectrum and point regressions as not evaluable. Without the key the v0.1.2 path is unchanged and such records are refused. Hold windows keep `hold_start_s` as time zero; one interpolated observed point is inserted at each hold boundary between the two real force samples that straddle it, and records report `score_offset_s`. Offsets above 1.5 force periods or an invalid straddling sample make the hold not evaluable. `tre_hold` and `tre_s3` are unchanged. `replay` omits `fz_n` for hold-only models.

### Known limitation

- Kept from v0.1.2 for identical outputs, fix planned for v0.1.4: when force samples coincide exactly with pose samples at both run ends, the bracket rule accepts a run ending at a pose break while stationary contact continues. Pinned by a strict expected-failure test.
