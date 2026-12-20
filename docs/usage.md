# Planning a replay and comparison

[Overview](../README.md) · [Architecture](architecture.md) · [Interfaces](interfaces.md)

Use this walkthrough to design an adapter or review an experiment with your own motion and observation records. The example follows a press, a hold and a release. A stroke adds a sliding interval. The same checks apply to both actions.

## Supply an experiment profile

Install the [source checkout](../README.md#quick-start) in editable mode. The engine reads one UTF-8 JSON object from the absolute path in `TRE_PROFILE`. Keep that file outside the checkout. Start a new process after changing the file. The loader rejects missing files, duplicate keys, non-finite numbers and changes detected at a provenance check.

Run `python tools/check_profile.py --keys --tests` to list the lookup names without a profile. Each dotted name traverses nested JSON objects. A name may select a complete table or object. Inspect the consuming code for its columns and units. The key list contains no example values.

| Group | Meaning | Source |
| --- | --- | --- |
| `variant` | Geometry description, part roles, projection convention and response reference | [Profile validator](../world/variant.py) |
| `geometry` | Motion programs, clocks, scene settings, observation layout, contracts and geometry checks | [World state](../world/), [contact field](../contact_field/), [contracts](../episode_contract/) |
| `plane`, `materials` | Planar fixture, material tables, reference identity and material holdout | [Material library](../synth/library.py) |
| `response`, `motion`, `ablation` | Response assumptions, action matrix and interventions | [Generator](../synth/layer3_gen.py) |
| `model`, `matrix` | Predictor settings, inventory and split expectations | [Models](../forward_models/), [inventory](../benchmark/provenance.py) |
| `sensitivity`, `validation` | Perturbations, thresholds and controls | [Sensitivity](../benchmark/l3_gates.py), [scoring](../tools/s2r3_score.py) |
| `anchor`, `trace` | Independent geometry check and local visualization inputs | [Geometry check](../tools/s2_anchor.py), [trace renderer](../tools/example_trace.py) |
| `tests` | Independent fixtures and expected results, grouped by test module | [Tests](../tests/) |

Use `python tools/check_profile.py --tests` to check key availability, contract digests and inventory before running the [reproduction protocol](evaluation.md). This preflight cannot establish that a supplied material description is physically accurate.

## Inspect a generated touch

After generating a matrix, run the following from the checkout root in a Python session with the same environment. It selects a stroke from the inventory and checks the output clock against the query.

```python
from pathlib import Path
import numpy as np
from benchmark.provenance import read
from episode_contract import EpisodeV2
from tools.s2_models import AnalyticR2

root = Path("experiments/layer3")
order = read(root / "matrix.json")["spec"]["order"]
key = next(name for name, seed in order if "__ballstroke_" in name)
episode = EpisodeV2.load(root / "episodes" / key)
query = episode.query()
prediction = AnalyticR2().predict(query)
np.testing.assert_array_equal(prediction.t_s, query.t_s)
print(query.action_type, prediction.marker_disp_px.shape)
```

## Prepare the records

- Choose a question before selecting data. To compare response models, give each model the same query. To compare materials, keep the prescribed motion and geometry fixed where possible and collect a separate observation for each material.
- Record the action, timestamps, poses, coordinate conventions and material identity. Keep enough information to match each marker to its reference position.
- Align the observation clock with the motion clock using an independently observed event. Record the alignment method. Shifting each prediction to match its own peak would hide timing errors.
- Bind the contact field to the episode. Verify its identity and check that the time axis, pose sequence, feature table and availability mask agree with the episode.

## Trace a press

| Interval | Look for | How to interpret a discrepancy |
| --- | --- | --- |
| Approach | Body force in free space and a clear contact onset | An early response can indicate an offset in time or contact position |
| Loading | Force along the local normal as the surfaces move together | A tilted contact can expose a frame or sign error |
| Hold | Force and marker motion while the pose stays fixed | Continued change may reflect a time-dependent response or measurement drift |
| Release | Unloading response and the loss of a valid contact basis | Keep release separate from loading, even at matching poses |
| Separation | Free-space body force and missing contact components | Filling the contact components with zeros would create extra samples in the force score |

Build the input view with `EpisodeV2.query()`. Give only that view to the predictor. Keep the observation aside. Once a `TactileOut` is available, verify its timestamps and marker correspondence before matching it to `EpisodeV2.out`.

## Extend the comparison to a stroke

Use a motion with both a normal hold and tangential travel. Check the orientation of the contact tangents and image axes before interpreting the direction of marker motion. Review direction reversals separately from steady travel. A speed magnitude alone cannot tell whether markers moved with or against the stroke.

## Read the result

| Question | Evidence to report |
| --- | --- |
| Was normal force reproduced? | Normal-force error in newtons by motion interval, with the count of eligible and compared frames |
| Did the spatial response agree? | Marker displacement error in pixels over matched, valid markers, with coverage by interval |
| Did the timing agree? | Contact and release timing differences on the common clock |
| Does the comparison transfer? | Results on held-out motions or materials, grouped by the factor being tested |

Use the same eligible observations for every model. Flag missing predictions against eligible observations and report how many remain for a paired comparison. If nothing can be compared, report the result as unavailable. A model must not improve its apparent score by dropping difficult frames.

For a material holdout, keep every episode from the held-out material outside training and model selection. Repeat the same motion before interpreting small differences between materials. If the difference falls within the spread of repeated observations, the experiment has yet to establish that the materials can be distinguished.

## Before testing feedback

Write down which feature of the response the device should preserve. Measure the delivered effect independently of the command. Keep the response comparison, the delivery measurement and any human judgement as separate results. Each answers a different question about the end-to-end system.
