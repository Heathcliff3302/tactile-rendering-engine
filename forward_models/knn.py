"""Nearest-neighbour data baseline: the simplest model that learns only from data.

Each training frame becomes one sample: features from the layer-1 query (the
material card's physical parameters, probe geometry, contact position, approach,
tangential travel since contact), targets = that frame's marker field, force and
depth. Prediction averages the k nearest training frames by inverse distance.

It knows no physics, so it shows how far plain data coverage goes, and where it
fails (unseen locations, unseen materials) is exactly what a real learned model
has to fix.
"""

from __future__ import annotations
from tre_config import param

import numpy as np

from .base import Prediction

_REFERENCE_COMPLIANCE = param("model.reference_compliance")


def frame_features(query) -> np.ndarray:
    material = query.material
    c = material.compliance
    soft = c / (c + _REFERENCE_COMPLIANCE)
    radius = query.probe.radius_m or 0.0
    pos = query.probe_pos_m
    in_contact = pos[:, 2] > 0.0
    travel = np.zeros((query.n_frames, 2))
    start = None
    for i in range(query.n_frames):
        if in_contact[i]:
            start = pos[i, :2] if start is None else start
            travel[i] = pos[i, :2] - start
        else:
            start = None
    static = [soft, material.poisson_ratio.value, material.friction_static.value,
              material.friction_kinetic.value, 1.0 / radius if radius else 0.0]
    cols = [np.tile(static, (query.n_frames, 1)), pos, travel]
    return np.hstack(cols).astype(np.float64)


class KNNModel:
    model_id = "knn_frames_v1"
    role = "baseline"

    def __init__(self, *, k: int = param("model.knn_k"), max_samples: int = param("model.knn_max_samples"), seed: int = param("model.knn_seed")):
        self.k = k
        self.max_samples = max_samples
        self.seed = seed

    def fit(self, episodes):
        feats, markers, forces, depths = [], [], [], []
        self._has_depth = all(e.depth_m is not None for e in episodes)
        self._n_markers = episodes[0].sensor.n_markers
        for episode in episodes:
            if episode.sensor.n_markers != self._n_markers:
                raise ValueError("kNN needs one shared marker layout")
            feats.append(frame_features(episode.query()))
            # Missing markers become zero targets; valid masks are not modelled here.
            markers.append(np.nan_to_num(episode.marker_disp_m).reshape(episode.n_frames, -1))
            forces.append(episode.force_n)
            if self._has_depth:
                depths.append(episode.depth_m.reshape(episode.n_frames, -1))
        x = np.vstack(feats)
        rng = np.random.default_rng(self.seed)
        keep = np.arange(x.shape[0])
        if keep.size > self.max_samples:
            keep = np.sort(rng.choice(keep, self.max_samples, replace=False))
        self._mean = x.mean(axis=0)
        self._scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
        self._x = (x[keep] - self._mean) / self._scale
        self._markers = np.vstack(markers)[keep]
        self._forces = np.vstack(forces)[keep]
        self._depths = np.vstack(depths)[keep] if self._has_depth else None
        self._depth_shape = episodes[0].sensor.depth_shape

    def predict(self, query) -> Prediction:
        x = (frame_features(query) - self._mean) / self._scale
        d2 = ((x[:, None, :] - self._x[None, :, :]) ** 2).sum(axis=-1)
        idx = np.argpartition(d2, self.k, axis=1)[:, : self.k]
        dist = np.sqrt(np.take_along_axis(d2, idx, axis=1))
        w = 1.0 / (dist + 1e-6)
        w /= w.sum(axis=1, keepdims=True)

        def blend(table):
            return np.einsum("tk,tkd->td", w, table[idx])

        markers = blend(self._markers).reshape(query.n_frames, self._n_markers, 2)
        depth = None
        if self._depths is not None:
            depth = blend(self._depths).reshape(query.n_frames, *self._depth_shape)
        return Prediction(markers, blend(self._forces), depth)
