"""Layer 1 command: the signed gap between the gel and the plate along the plate normal.

Positive gap = clearance above the surface; negative gap = nominal overlap of the
undeformed gel with the plate. Layer 1 only commands this; what the overlap does to
the gel is layer 3's question.
"""

from __future__ import annotations

import numpy as np

from .scenarios import PressProgram

PHASES = ("pre_contact", "approach", "press", "hold", "release", "retract", "post")


def _segments(program: PressProgram) -> list[tuple[str, float, float, float]]:
    """(phase, start_gap, end_gap, duration_s) in order."""
    p = program
    slow = p.slow_zone_m
    return [
        ("pre_contact", p.clearance_m, p.clearance_m, p.pre_s),
        ("approach", p.clearance_m, slow, (p.clearance_m - slow) / p.approach_rate_mps),
        ("press", slow, -p.depth_m, (slow + p.depth_m) / p.press_rate_mps),
        ("hold", -p.depth_m, -p.depth_m, p.hold_s),
        ("release", -p.depth_m, slow, (slow + p.depth_m) / p.press_rate_mps),
        ("retract", slow, p.clearance_m, (p.clearance_m - slow) / p.approach_rate_mps),
        ("post", p.clearance_m, p.clearance_m, p.post_s),
    ]


def duration_s(program: PressProgram) -> float:
    return sum(segment[3] for segment in _segments(program))


def gap_at(program: PressProgram, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Commanded gap (m) and phase index at times ``t_s``. Piecewise linear, continuous."""
    t_s = np.asarray(t_s, dtype=float)
    gap = np.full(t_s.shape, program.clearance_m)
    phase = np.full(t_s.shape, len(PHASES) - 1, dtype=np.int16)
    start = 0.0
    for index, (_, g0, g1, length) in enumerate(_segments(program)):
        inside = (t_s >= start) & (t_s < start + length)
        fraction = (t_s[inside] - start) / length if length > 0 else 0.0
        gap[inside] = g0 + (g1 - g0) * fraction
        phase[inside] = index
        start += length
    return gap, phase


#: Phases of a stroke program. A separate tuple; ``PHASES`` above is unchanged.
STROKE_PHASES = ("pre_contact", "approach", "press", "hold", "stroke", "hold2", "release", "retract", "post")


def _stroke_segments(p) -> list[tuple[str, float, float, float, float, float]]:
    """(phase, gap0, gap1, offset0, offset1, duration_s); offset is along the stroke direction."""
    slow, L = p.slow_zone_m, p.length_m
    return [
        ("pre_contact", p.clearance_m, p.clearance_m, 0.0, 0.0, p.pre_s),
        ("approach", p.clearance_m, slow, 0.0, 0.0, (p.clearance_m - slow) / p.approach_rate_mps),
        ("press", slow, -p.depth_m, 0.0, 0.0, (slow + p.depth_m) / p.press_rate_mps),
        ("hold", -p.depth_m, -p.depth_m, 0.0, 0.0, p.hold_s),
        ("stroke", -p.depth_m, -p.depth_m, 0.0, L, L / p.stroke_rate_mps),
        ("hold2", -p.depth_m, -p.depth_m, L, L, p.hold2_s),
        ("release", -p.depth_m, slow, L, L, (slow + p.depth_m) / p.press_rate_mps),
        ("retract", slow, p.clearance_m, L, L, (p.clearance_m - slow) / p.approach_rate_mps),
        ("post", p.clearance_m, p.clearance_m, L, L, p.post_s),
    ]


def stroke_duration_s(program) -> float:
    return sum(s[5] for s in _stroke_segments(program))


def stroke_at(program, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Commanded gap (m), offset along the stroke direction (m), phase index (STROKE_PHASES)."""
    t_s = np.asarray(t_s, dtype=float)
    segs = _stroke_segments(program)
    gap = np.full(t_s.shape, program.clearance_m)
    off = np.full(t_s.shape, program.length_m)
    phase = np.full(t_s.shape, len(segs) - 1, dtype=np.int16)
    start = 0.0
    for index, (_, g0, g1, o0, o1, length) in enumerate(segs):
        inside = (t_s >= start) & (t_s < start + length)
        f = (t_s[inside] - start) / length if length > 0 else 0.0
        gap[inside] = g0 + (g1 - g0) * f
        off[inside] = o0 + (o1 - o0) * f
        phase[inside] = index
        start += length
    return gap, off, phase


def program_rate(program: "PressProgram", t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate gap rate and phase at each requested time."""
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


def stroke_rate(program, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic (d gap/dt, d offset/dt, phase) of a stroke program at ``t_s``."""
    t_s = np.asarray(t_s, dtype=float)
    segs = _stroke_segments(program)
    gr = np.zeros(t_s.shape)
    orate = np.zeros(t_s.shape)
    phase = np.full(t_s.shape, len(segs) - 1, dtype=np.int16)
    start = 0.0
    for index, (_, g0, g1, o0, o1, length) in enumerate(segs):
        inside = (t_s >= start) & (t_s < start + length)
        if length > 0:
            gr[inside] = (g1 - g0) / length
            orate[inside] = (o1 - o0) / length
        phase[inside] = index
        start += length
    return gr, orate, phase
