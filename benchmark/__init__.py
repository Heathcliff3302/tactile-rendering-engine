"""Benchmark: splits, metrics and the runner that defines "reproduced"."""

from .metrics import Accumulator, accumulate, summarise
from .run import REPORT_SCHEMA, benchmark, evaluate, evidence_class
from .splits import random_split, split_by_material, split_by_tag

__all__ = [
    "Accumulator", "REPORT_SCHEMA", "accumulate", "benchmark", "evaluate", "evidence_class",
    "random_split", "split_by_material", "split_by_tag", "summarise",
]
