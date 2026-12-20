# Planning a replay and comparison

[Overview](../README.md) · [Architecture](architecture.md) · [Interfaces](interfaces.md)

Use this walkthrough to design an adapter or review an experiment with your own motion and observation records. The example follows a press, a hold and a release. A stroke adds a sliding interval. The same checks apply to both actions.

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
