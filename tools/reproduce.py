"""Run the complete synthetic evaluation in a fresh checkout using this Python."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="print commands without creating outputs")
    options = parser.parse_args()
    if not options.plan:
        sys.path.insert(0, str(ROOT))
        from tre_config import profile_digest
        fingerprint = profile_digest()
        existing = [s for s in ("layer3", "world/matrix", "world/ball", "m0", "s2", "s2-r3")
                    if (EXP / s).exists() and any((EXP / s).iterdir())]
        if existing:
            parser.error(f"existing results {existing}, use a fresh checkout")
        (EXP / "s2").mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0")

    def invoke(*args, reference=False):
        argv = [sys.executable, "-B", "-u", *args]
        print("+", " ".join(argv), flush=True)
        if options.plan:
            return
        if profile_digest() != fingerprint:
            raise RuntimeError("Profile changed during reproduction")
        result = subprocess.run(argv, env=env, cwd=ROOT)
        if not reference:
            result.check_returncode()
            return
        # This reference deliberately carries the fault on a biased static model.
        # A failing historical gate must be an observed score, never a runtime error.
        report = json.loads((EXP / "layer3/m0prime_report.json").read_text(encoding="utf-8"))
        failed = [key for key, value in report["gates"].items() if not value]
        if (report["scorer"] != "S2-r2" or len(report["gates"]) != 12
                or set(failed) != {"L3-G9_unload_visible", "L3-G11_stroke_marker_gain"}
                or result.returncode != 1):
            raise RuntimeError(f"unexpected reference outcome {failed}, exit {result.returncode}")
        print("Analytic intervention control, failed checks", failed, flush=True)

    def pipeline():
        invoke("-m", "benchmark.check_scene")
        invoke("-m", "benchmark.run_m0")
        invoke("-m", "contact_field.run", "--matrix")
        invoke("-m", "contact_field.replay", "--matrix")
        invoke("-m", "contact_field.run", "--ball", "--matrix")
        invoke("-m", "synth.layer3_gen", "--matrix")
        invoke("tools/s2_audit.py", "pre")
        invoke("-m", "experiments.l3_g6_run")
        invoke("tools/s2r3_dev.py")
        invoke("tools/s2_score.py", reference=True)
        invoke("tools/s2r3_score.py")
        invoke("tools/s2r3_audit.py")
        invoke("tools/s2r3_slices.py")

    if options.plan:
        return pipeline()
    with tempfile.TemporaryDirectory(dir=EXP) as temp:
        env.update(TMPDIR=temp, TEMP=temp, TMP=temp)
        pipeline()


if __name__ == "__main__":
    run()
