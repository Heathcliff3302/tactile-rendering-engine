# tactile-rendering-engine

**触觉渲染引擎 · Virtual Immersion · Phase 3**

Press a virtual surface, hold still, then slide across it. What changes when the material changes? Which of those changes should a feedback device reproduce?

`tactile-rendering-engine` is the third project in the Virtual Immersion series. It connects virtual contact, material response and tactile feedback. The immediate goal is to describe a touch precisely enough to replay it, compare a prediction with an observation and decide which parts of the response matter for rendering.

**v0.1.0 is a documentation release.** It contains the system architecture, interface contracts and a guide to designing a compatible experiment. The response model is still experimental. This repository contains no executable engine, datasets or reference runs. There is nothing to install.

[Status](#status) · [Project lineage](#project-lineage) · [Five-layer pipeline](#five-layer-pipeline) · [Usage](#usage) · [Validation](#validation) · [Repository structure](#repository-structure)

## Status

| Area | What the design covers | Open question |
| --- | --- | --- |
| Motion and contact | Replay a press or a stroke against a surface on a shared timeline | Can independent observations be aligned to the same event? |
| Material response | Predict force and a field of marker displacements from the contact history and material description | Which model transfers to new motions and materials? |
| Real-to-simulation comparison | Compare a physical observation with a prediction for the corresponding motion | How much disagreement comes from timing, geometry or material response? |
| Tactile targets | Select the response features that a device should reproduce | Which features preserve a perceptible material difference? |
| Feedback | Compare the requested effect with an independent measurement of the delivered effect | Can a user distinguish the intended materials across devices? |

## Project lineage

- [Phase 1 · isaacsim-rigid-contact-pipeline](https://github.com/Heathcliff3302/isaacsim-rigid-contact-pipeline) established a rigid-contact reference in Isaac Sim and a way to record and replay interactions.
- [Phase 2 · tactile-render-stack](https://github.com/Heathcliff3302/tactile-render-stack) moved rigid contact to a CPU pipeline and connected five layers through explicit contracts.
- **Phase 3 · tactile-rendering-engine** keeps the five-layer architecture and follows the response from a virtual contact through to the effect a person receives. Material response is the current focus. Measurement devices connect through an observation interface.

## Five-layer pipeline

```mermaid
flowchart LR
    W[World state] --> C[Contact field]
    C --> R[Material response]
    A[Material description] --> R
    R --> P[Predicted touch]
    P --> E[Response comparison]
    O[Observed touch] --> E
    P -.-> T[Tactile target]
    T -.-> D[Device command]
    D -.-> F[Measured feedback]
    F -.-> V[Delivery comparison]
    T -.-> V
```

Solid arrows describe the offline comparison. Dashed arrows show the planned feedback path. A force prediction can agree with a recorded touch while a device still fails to reproduce it. The two comparisons therefore need separate evidence.

See [Architecture](docs/architecture.md) for the responsibilities of each layer and the boundary between replay and feedback.

## Usage

Start with the [press and stroke walkthrough](docs/usage.md). It follows a single touch from its motion record to a comparison of force and marker motion. Use the [interface reference](docs/interfaces.md) to map your own records onto the same timeline.

A useful first check is a tilted press. The force along the surface normal can differ from the force along a fixed body axis. A comparison that silently substitutes one for the other may attribute a change in orientation to the material.

## Validation

Report loading, holding, release and sliding separately. Count the observations available for each comparison. A lower average force error can hide a worse loading response, and a missing marker can look like perfect agreement if both records fill the gap with zero.

Physical agreement, feedback delivery and perceptual fidelity remain open. This release makes no accuracy, real-time performance or hardware compatibility claim.

## Repository structure

| Document | Use it to |
| --- | --- |
| [Architecture](docs/architecture.md) | Locate the producer and consumer of each record |
| [Interfaces](docs/interfaces.md) | Check field meanings, coordinate frames, units and missing values |
| [Usage](docs/usage.md) | Plan a replay, compare materials and diagnose an invalid comparison |
