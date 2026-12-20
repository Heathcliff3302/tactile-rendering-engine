"""What "reproduced" means, as numbers.

Primary: marker displacement (marker-led). Auxiliary:
depth map. Force is reported alongside, Fz and tangential separately, so a
model cannot hide a bad shear field behind a good normal force.

Marker RMSE is per displacement component, over valid markers only. The
relative marker error divides by the RMS of the true field over contact frames,
so it compares across materials whose deformation differs by an order of magnitude.
"""

from __future__ import annotations
from tre_config import param

import numpy as np

CONTACT_FORCE_N = param("validation.contact_force_n")


class Accumulator:
    def __init__(self):
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, error: np.ndarray) -> None:
        """Accumulate the squares of ``error`` (residuals, or true values for an RMS)."""
        error = np.asarray(error, dtype=np.float64)
        self.sums[name] = self.sums.get(name, 0.0) + float(np.sum(error**2))
        self.counts[name] = self.counts.get(name, 0) + int(error.size)

    def rms(self, name: str) -> float | None:
        count = self.counts.get(name, 0)
        return float(np.sqrt(self.sums[name] / count)) if count else None


def accumulate(acc: Accumulator, episode, pred) -> None:
    valid = episode.marker_valid
    true_m = episode.marker_disp_m
    if pred.marker_disp_m.shape != true_m.shape:
        raise ValueError(f"marker prediction shape {pred.marker_disp_m.shape} != {true_m.shape}")
    err = (pred.marker_disp_m - true_m)[valid]
    acc.add("marker", err)
    contact = episode.force_n[:, 2] > CONTACT_FORCE_N
    mask = valid & contact[:, None]
    acc.add("marker_contact", (pred.marker_disp_m - true_m)[mask])
    acc.add("marker_true_contact", true_m[mask])
    acc.add("fz", pred.force_n[:, 2] - episode.force_n[:, 2])
    acc.add("ft", pred.force_n[:, :2] - episode.force_n[:, :2])
    if episode.depth_m is not None and pred.depth_m is not None:
        acc.add("depth", pred.depth_m - episode.depth_m)


def summarise(acc: Accumulator) -> dict:
    marker_true = acc.rms("marker_true_contact")
    marker_contact = acc.rms("marker_contact")
    rel = None
    if marker_true and marker_contact is not None:
        rel = marker_contact / marker_true

    def mm(value):
        return None if value is None else value * 1e3

    return {
        "marker_rmse_mm": mm(acc.rms("marker")),
        "marker_rmse_contact_mm": mm(marker_contact),
        "marker_true_rms_contact_mm": mm(marker_true),
        "marker_rel_rmse_contact": rel,
        "fz_rmse_n": acc.rms("fz"),
        "ft_rmse_n": acc.rms("ft"),
        "depth_rmse_mm": mm(acc.rms("depth")),
    }
