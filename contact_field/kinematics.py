"""Compute relative surface velocity. Negative normal speed means approach."""

from __future__ import annotations

import numpy as np

from world.scenarios import PressProgram
from world.trajectory import _segments


def point_velocity(x: np.ndarray, t: np.ndarray, v_body: np.ndarray | None, omega: np.ndarray | None,
                   obj) -> np.ndarray:
    """Velocity of world points ``x`` (N, 3) on a rigid body at origin ``t`` relative to ``obj``."""
    x = np.asarray(x, dtype=float)
    v = np.zeros_like(x) if v_body is None else np.broadcast_to(np.asarray(v_body, float), x.shape).copy()
    if omega is not None:
        v = v + np.cross(np.asarray(omega, float), x - np.asarray(t, float))
    return v - obj.surface_velocity(x)


def decompose(v: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vn (N,), vt (N, 3)) with ``vn = v . n`` and ``vt = v - vn n``; ``n`` are unit normals."""
    vn = np.einsum("ij,ij->i", v, n)
    return vn, v - vn[:, None] * n


def program_velocity(program: PressProgram, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytic d(gap)/dt (m/s) and phase index at ``t_s``, same segment rule as ``gap_at``."""
    t_s = np.asarray(t_s, dtype=float)
    segments = _segments(program)
    rate = np.zeros(t_s.shape)
    phase = np.full(t_s.shape, len(segments) - 1, dtype=np.int16)
    start = 0.0
    for index, (_, g0, g1, length) in enumerate(segments):
        inside = (t_s >= start) & (t_s < start + length)
        rate[inside] = (g1 - g0) / length if length > 0 else 0.0
        phase[inside] = index
        start += length
    return rate, phase
