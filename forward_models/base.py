"""The forward-model interface: layer 1 query in, gel deformation + force out.

A forward model is what Phase 3 calls "learned layers 2 + 3". It is fitted on
whole episodes and evaluated on ``Query`` objects that carry no outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from episode_contract import Episode, Query


@dataclass
class Prediction:
    marker_disp_m: np.ndarray          # (T, M, 2)
    force_n: np.ndarray                # (T, 3)
    depth_m: np.ndarray | None = None  # (T, H, W), auxiliary


class ForwardModel(Protocol):
    model_id: str
    #: "reference" models are benchmark instruments, not candidates (zero, oracle).
    role: str

    def fit(self, episodes: Sequence[Episode]) -> None: ...

    def predict(self, query: Query) -> Prediction: ...


class ZeroModel:
    """Predicts no deformation and no force. The floor every candidate must clear."""

    model_id = "zero_v1"
    role = "reference"

    def fit(self, episodes):
        return None

    def predict(self, query: Query) -> Prediction:
        n_frames, n_markers = query.n_frames, query.sensor.n_markers
        depth = None
        if query.sensor.depth_shape is not None:
            depth = np.zeros((n_frames, *query.sensor.depth_shape))
        return Prediction(np.zeros((n_frames, n_markers, 2)), np.zeros((n_frames, 3)), depth)
