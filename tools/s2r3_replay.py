"""Repeat R3 in memory, comparing to a locally recorded score without replacing it."""
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

# Match the reference process before importing the numerical stack.
if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")

from benchmark.provenance import bind, digest, read, require, verified
from benchmark.run_m0prime import EPISODES
from tools.s2r3_score import REPORT, run, selection_for, version


def stable(report):
    return {k: v for k, v in report.items() if k not in ("seconds", "result_digest")}


def main():
    choice = selection_for(version())
    old = read(REPORT)
    require(choice["matrix_sha256"] == old["dataset"]["sha256"], "requires original run matrix")
    current = run(write=False)
    bind(old, verified(EPISODES))
    require(old == read(REPORT) and choice == selection_for(version()), "inputs changed")
    require(current["all_passed"] and digest(stable(current)) == digest(stable(old)), "score drift")
    print("Reproduced without overwriting", digest(stable(current)))


if __name__ == "__main__":
    main()
