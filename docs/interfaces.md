# Interface reference

[Overview](../README.md) · [Architecture](architecture.md) · [Usage](usage.md)

This document defines the records exchanged during an offline touch experiment. The [Python episode implementation](../episode_contract/episode.py) stores metadata in `episode.json` and arrays in `arrays.npz`. Keep the referenced contact record with the episode when moving a run.

## Operations

| Operation | Accepts | Returns or establishes |
| --- | --- | --- |
| `EpisodeV2.load` | An episode and its referenced contact record | An episode whose clock, poses, contact summary and record identity agree |
| `EpisodeV2.query()` | An episode | `QueryV2`, with the observed response excluded |
| `fit(episodes)` | Training episodes with observations, for models that need training | Updates the predictor in place |
| `predict(query)` | A single `QueryV2` | A predicted `TactileOut` on the query clock |

An evaluator keeps the observed `EpisodeV2.out` separate until prediction is complete. The prediction and the observation have the same output contract. An episode identifier is for matching records. It must never serve as a lookup key for the answer during prediction.

## QueryV2

Let **T** denote the number of timestamps, **C** the number of contact features and **M** the number of reference markers. The [feature descriptor](../episode_contract/contact_b.py) defines the order, meaning and unit of each contact column. The [marker layout](../episode_contract/markers.py) defines the reference positions and their order. Both records must agree on the sampling clock and marker convention.

| Field | Form | Meaning |
| --- | --- | --- |
| `episode_id` | Identifier | Joins inputs and observations for the same touch |
| `action_type` | `press` or `stroke` | Motion family for the episode |
| `a` | `MaterialA` | Material description with units, availability and provenance |
| `t_s` | T | Strictly increasing sample times in seconds |
| `pose_body` | T poses | Body position in world coordinates in metres, followed by a scalar-first unit quaternion in (w, x, y, z) order |
| `b` | T × C | Time-ordered geometric and motion features, including contact state |
| `b_available` | T × C, boolean | Whether the corresponding contact feature is defined |
| `field_ref` | Record reference | Identifies the contact field and its geometry and supports integrity checks |
| `finger_probe` | Contract reference | Identifies the versioned response contract for the fingertip and probe |
| `sensor` | Observation descriptor | Identifies the projection and reference marker layout |

### Material and contact semantics

A material property may be `given`, `unavailable` or `not_applicable`. A property that applies but has no observation is different from one that has no meaning for the material. Preserve this distinction when translating records.

Read `b` together with `b_available`. For example, a surface outside contact has no footprint, so its footprint area can be recorded as zero. Its tangential contact speed is undefined. A stationary contact can have a valid speed of zero. Those cases must remain distinguishable.

The normal motion state describes approach, pressing, holding, release or absence of contact. Sliding is a separate tangential state. A stroke can slide while the normal motion is holding.

## TactileOut

| Field | Form | Meaning |
| --- | --- | --- |
| `t_s` | T | Same timestamps as the query, in seconds |
| `force_body_n` | T × (x, y, z) | Force exerted by the object on the contacting body, in body axes, in newtons |
| `force_contact_n` | T × (normal, tangent, bitangent) | The same force in the local contact basis, in newtons |
| `marker_disp_px` | T × M × (u, v) | Image displacement of each marker from its reference position, in pixels |
| `marker_valid` | T × M, boolean | Whether each marker observation is usable at that time |
| `marker_disp_surface_m` | T × M × (x, y, z) | Derived surface displacement in body axes, in metres |

### Frames and validity

- **Force direction.** Use the force of the object on the contacting body throughout. Reverse an external reaction-force convention before comparing records if it points the other way.
- **Contact basis.** The contact record defines the ordered normal and tangent directions. The first component of `force_contact_n` is the normal force. A body-axis component is interchangeable with it only when the axes coincide with the same sign.
- **Free space.** Body force is zero. With no valid contact basis, every component of the contact-frame force is `NaN`. A partly missing contact vector is invalid.
- **Missing basis during contact.** Keep the timestamp and any valid body-frame observations. Exclude that row from a normal-force comparison and report its absence.
- **Marker identity.** Compare displacements only for corresponding markers with compatible reference positions. Apply the validity masks before computing discrepancies. A marker that disappears has no measured displacement at that time.
- **Derived quantities.** Surface displacement depends on the observation geometry. It is separate from the pixel measurement and cannot serve as independent confirmation of that measurement.

## Rejecting incompatible records

Reject an episode if its referenced record has changed, its timestamps are out of order, its fields disagree on the time axis, or the availability mask `b_available` has a different shape from the feature table `b`. Resolve differences in clock, orientation and layout before comparing outputs. Preserve any gaps explicitly so that a report can distinguish a failed prediction from an unavailable observation.
