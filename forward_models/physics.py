"""Physics models built on the synthetic contact code.

``HertzHalfSpaceBaseline`` is the textbook baseline: Hertz half-space normal
contact, Mindlin stick stiffness and Coulomb friction from the material card.
Its one free parameter, the gel modulus, is fitted on training forces. It has
no thin-layer stiffening and no incompressible bulge, so on real data it is
the bar a learned model must clear (Phase 2 P2.5 survives here as this baseline).

``SynthOracle`` re-runs the exact generator without noise. It only makes sense
on synthetic data and measures the benchmark's noise floor.
"""

from __future__ import annotations
from tre_config import param

import numpy as np

from synth.hertz_gel import CLEAN, SynthConfig, simulate

from .base import Prediction

_TEXTBOOK = SynthConfig(thin_layer=False, bulge_coeff=0.0,
                        marker_noise_m=0.0, force_noise_n=0.0, depth_noise_m=0.0)


class HertzHalfSpaceBaseline:
    model_id = "hertz_halfspace_mindlin_coulomb_v1"
    role = "baseline"

    def __init__(self, *, modulus_grid_pa=None):
        self.modulus_grid_pa = (np.geomspace(*param("model.modulus_grid_pa")) if modulus_grid_pa is None
                                else np.asarray(modulus_grid_pa))
        self.gel_modulus_pa: float | None = None

    def _sse(self, episodes, modulus: float) -> float:
        total = 0.0
        for episode in episodes:
            pred = simulate(episode.query(), _TEXTBOOK, gel_modulus_pa=modulus, fields=False)
            total += float(np.sum((pred["force_n"][:, 2] - episode.force_n[:, 2]) ** 2))
        return total

    def fit(self, episodes):
        """Least squares on Fz: coarse log grid, then golden-section on log E."""
        errors = [self._sse(episodes, m) for m in self.modulus_grid_pa]
        best = int(np.argmin(errors))
        lo = np.log(self.modulus_grid_pa[max(best - 1, 0)])
        hi = np.log(self.modulus_grid_pa[min(best + 1, len(self.modulus_grid_pa) - 1)])
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        for _ in range(40):
            m1, m2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            if self._sse(episodes, np.exp(m1)) < self._sse(episodes, np.exp(m2)):
                hi = m2
            else:
                lo = m1
        self.gel_modulus_pa = float(np.exp((lo + hi) / 2.0))

    def predict(self, query) -> Prediction:
        if self.gel_modulus_pa is None:
            raise RuntimeError("fit() first")
        out = simulate(query, _TEXTBOOK, gel_modulus_pa=self.gel_modulus_pa)
        return Prediction(out["marker_disp_m"], out["force_n"], out["depth_m"])


class SynthOracle:
    model_id = "synthetic_oracle_v1"
    role = "reference"

    def __init__(self, config: SynthConfig = CLEAN):
        self.config = config

    def fit(self, episodes):
        if not all(e.synthetic for e in episodes):
            raise ValueError("the oracle is only defined on synthetic data")

    def predict(self, query) -> Prediction:
        out = simulate(query, self.config)
        return Prediction(out["marker_disp_m"], out["force_n"], out["depth_m"])
