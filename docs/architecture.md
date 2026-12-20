# Architecture

[Overview](../README.md) · [Interfaces](interfaces.md) · [Usage](usage.md)

A **touch episode** is one interaction on a shared timeline. The motion record describes what moved. The contact field describes where the surfaces met. The response describes how the contact felt in terms of observable physical signals. A rendering target selects what a device should reproduce.

## Layer responsibilities

| Layer | Consumes | Produces | Boundary |
| --- | --- | --- | --- |
| World state | Scene geometry and prescribed motion | Timestamped body poses in a world frame | Owns the replay clock and the motion |
| Contact detection | Geometry and poses | A contact field, a frame summary and a local contact basis when defined | Describes geometric overlap and motion |
| Material response | Material description and time-ordered contact information | Predicted force and marker displacement | Predicts observable response without access to the answer for the episode |
| Tactile target | Response and intended interaction | A device-independent description of the desired effect | Planned. Selects which features should survive a device change |
| Actuation | Target and device capabilities | Device commands | Planned. Delivery is checked against an independent measurement |

The first three layers define the offline path. During replay the prescribed trajectory stays fixed. A prediction cannot change the motion that produced its input. A physical feedback loop would also need a controller, a time budget and a measurement of the delivered effect.

## What crosses the response boundary

```mermaid
flowchart TD
    M[Motion record] --> C[Contact record]
    C --> Q[QueryV2]
    M --> Q
    A[MaterialA] --> Q
    Q --> R[Response model]
    R --> P[Predicted TactileOut]
    P --> E[Compare on shared support]
    O[Observed TactileOut] --> E
```

An `EpisodeV2` binds input records to an observation for training or evaluation. Its `query()` view exposes the motion, material and contact information needed for prediction. The evaluator retains the observed response. An observation can come from an external instrument if its clock, reference frame and validity rules are known.

The contact record carries more detail than the per-frame summary. Keep the record reference with the episode so a consumer can check that the poses, times and summaries describe the same interaction. Changing the geometry or motion invalidates that association.

## What can be reused

| Change under study | Keep fixed | Revisit |
| --- | --- | --- |
| Different response model | Query and observed response | Prediction and comparison |
| Different material under prescribed motion | Trajectory and contact geometry, if both remain unchanged | Material description, prediction and the observation for that material |
| Different contact direction | Material and object identity | Pose history, contact basis, field and response |
| Different observation layout | Physical interaction, if independently verified | Point correspondence, reference positions and validity masks |
| Different feedback device | Desired tactile effect | Device mapping and delivery measurement |

A motion controlled by force may follow a different path on a different material. In that case the actual paths must be recorded and their contact fields rebuilt. Reusing one contact history would answer the narrower question of how the materials respond to identical prescribed motion.

## From observations to feedback

The real-to-simulation comparison asks whether a model can predict the observed response to a known motion. Start with repeated presses, check alignment and assess repeatability. Reserve independent motions to test whether the agreement transfers. A stroke then adds tangential motion and direction changes.

A later rendering experiment asks a different question. For example, the change in resistance as a finger begins to slide may be worth preserving across devices. Pixel displacement depends on the observation layout, so a device command cannot be inferred from its magnitude alone. The target must describe the desired effect, the delivery check must measure it, and a perceptual study must establish whether users can tell the materials apart.
