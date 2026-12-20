"""Declared synthetic data. Pipeline checks only; never evidence about the real fingertip."""

from .hertz_gel import CLEAN, MODEL_ID, SynthConfig, generate, simulate
from .library import (location_cell, make_dataset, press_trajectory, stroke_trajectory,
                      synthetic_materials, synthetic_sensor)

__all__ = [
    "CLEAN", "MODEL_ID", "SynthConfig", "generate", "location_cell", "make_dataset",
    "press_trajectory", "simulate", "stroke_trajectory", "synthetic_materials", "synthetic_sensor",
]
