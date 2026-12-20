"""Run L3-G6 on the enhanced matrix, plus the sabotage switches under the declared subsets."""
import json
import pathlib
import sys
import time

from benchmark.l3_gates import g6, g6_single, g6_joint
from benchmark.provenance import verified, digest, require
from synth.layer3_gen import GenConfig, load_kinematics, kinematic_name, press_scenarios, stroke_scenarios
from synth.library import REFERENCE_MATERIAL, synthetic_materials_a

t0 = time.perf_counter()
base = pathlib.Path(__file__).resolve().parent / "layer3"
fp = verified(base / "episodes")
root = base / "records"
kp = [load_kinematics(root / kinematic_name(s)) for s in press_scenarios()]
ks = [load_kinematics(root / kinematic_name(s)) for s in stroke_scenarios()]
ref = next(a for a in synthetic_materials_a() if a.material_id == REFERENCE_MATERIAL)
print(f"press records {len(kp)}  stroke records {len(ks)}  ({time.perf_counter() - t0:.0f} s)")

r = g6(kp, ks, ref)
print(f"{'slot':24s} {'pert':5s} {'subset':38s} {'frames':>6s} {'ratio':>7s} {'status':6s} | "
      f"{'full ratio':>10s} {'frames':>6s} | per depth")
for k, v in r["single"].items():
    sub = f"{'' if v['subset']['depth_m'] is None else str(v['subset']['depth_m'] * 1e3) + 'mm '}{'+'.join(v['subset']['phases'])}"
    pdep = "  ".join(f"{d} {x['ratio_sigma']:.2f}" for d, x in v["per_depth"].items())
    print(f"{k:24s} {v['perturbation']:5s} {sub:38s} {v['frames']:6d} {v['ratio_sigma']:7.2f} {v['status']:6s} | "
          f"{v['full_pool']['ratio_sigma']:10.2f} {v['full_pool']['frames']:6d} | {pdep}")
j = r["joint"]
print("joint singular values", [round(x, 3) for x in j["singular_values"]], "min", round(j["min_singular"], 3),
      j["status"], "N", j["frames"])
print("joint weakest direction", {k: round(v, 2) for k, v in j["weakest_direction"].items()})
print("joint column norms", {k: round(v, 2) for k, v in j["column_norms"].items()})
print("G6", r["status"])

print("-- sabotage under the declared subsets --")
sab = {}
for slot in ("compliance_pa_inv", "damping_gain", "damping_rate_exponent", "recovery_time_s",
             "relaxation_fraction", "relaxation_time_s", "friction_static", "friction_kinetic"):
    # Every fault is checked on its own declared subset.
    v = g6_single(kp, ks, ref, GenConfig(noise=False, ignore_slot=slot), only_slot=slot)[slot]
    sab[slot] = (v["ratio_sigma"], v["status"])
    print(f"ignore_slot={slot:24s} ratio {v['ratio_sigma']:.3f} {v['status']}")
rc = g6_joint(kp, ref, GenConfig(noise=False, collinear_tau=True))
print("collinear_tau joint singular values", [round(x, 4) for x in rc["singular_values"]],
      rc["status"])
out = base / "g6_report.json"
require(verified(base / "episodes") == fp, "matrix changed during G6")
report = {"g6": r, "sabotage_single": sab, "collinear_tau_joint": rc, "dataset": fp}
report["result_digest"] = digest(report)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("dataset fingerprint", fp)
print(f"total {time.perf_counter() - t0:.0f} s  -> {out}")
sys.exit(0 if r["status"] == "pass" else 1)
