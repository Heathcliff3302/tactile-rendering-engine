"""Small independent L1 -> L2 -> EpisodeV2 -> prediction check, without M0' data."""
from tre_config import param
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from contact_field.run import default_grid
from contact_field.replay import check_consistency, load_record, load_world
from episode_contract import EpisodeV2
from episode_contract.markers import marker_layout
from forward_models.analytic_ab import AnalyticABBaseline
from synth.layer3_gen import build_kinematics, make_episode, press_scenarios, stroke_scenarios
from synth.library import REFERENCE_MATERIAL, synthetic_materials_a
from world.variant import active_variant
from world.fingertip import FingertipModel


def require(condition, why):
    if not condition:
        raise ValueError(why)


def check(expected, work):
    profile = active_variant()
    require(profile.variant_id == expected, "unexpected active profile")
    model = FingertipModel()
    model.mj_assets()  # check every part before accessing a cached surface grid
    grid = default_grid(param("geometry.grid.binning"))
    layout = marker_layout(grid)
    mat = next(m for m in synthetic_materials_a() if m.material_id == REFERENCE_MATERIAL)
    results = {}
    for action, scenario in (("press", press_scenarios()[0]), ("stroke", stroke_scenarios()[0])):
        kin = build_kinematics(scenario, grid, work / "records")
        rec = load_record(kin.record_dir)
        require(check_consistency(rec, load_world(kin.record_dir))["consistent"], "inconsistent replay")
        ep = make_episode(kin, mat, layout, seed=param("matrix.smoke_seed"))
        saved = ep.save(work / "episodes" / ep.episode_id)
        loaded = EpisodeV2.load(saved, verify_record=True)
        require(loaded.field_ref["fingertip_variant"] == profile.ref(), "wrong geometry reference")
        require(loaded.source == "synthetic" and loaded.action_type == action, "wrong evidence or action")
        pred = AnalyticABBaseline().predict(loaded.query())
        contact = rec.n_contact > 0
        require(contact.any() and np.all(np.isfinite(pred.fn[contact])) and
                np.max(pred.fn[contact]) > 0, "invalid normal force")
        require(np.isfinite(pred.force_body_n).all(), "invalid body force")
        require(np.isfinite(pred.force_contact_n[contact]).all(), "invalid contact force")
        require(np.isnan(pred.force_contact_n[~contact]).all(), "contact basis without contact")
        require(np.isfinite(pred.marker_disp_px[pred.marker_valid]).all() and
                np.isfinite(pred.marker_disp_surface_m[pred.marker_valid]).all(), "invalid valid-point response")
        valid = pred.marker_valid & contact[:, None]
        disp = pred.marker_disp_px[valid]
        require(valid.any() and np.isfinite(disp).all() and np.any(disp != 0), "invalid marker field")
        require(np.all(np.diff(loaded.t_s) > 0) and np.array_equal(pred.t_s, loaded.t_s), "time mismatch")
        meta_file = saved / "episode.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["field_ref"]["fingertip_variant"]["content_hash"] = "0" * 64
        meta_file.write_text(json.dumps(meta), encoding="utf-8")
        try:
            EpisodeV2.load(saved)
        except ValueError as exc:
            require("changed since the record was built" in str(exc), "unexpected rejection")
        else:
            raise RuntimeError("tampered geometry hash accepted")
        results[action] = {"frames": len(contact), "contact_frames": int(contact.sum()),
                           "replay": True, "strict_load": True, "tamper_rejected": True}
    return {"profile": profile.ref(), "evidence_class": "pipeline_check_only",
            "geometry_source": model.provenance, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", default=param("variant")["variant_id"])
    args = parser.parse_args()
    root = Path("experiments")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as temp:
        print(json.dumps(check(args.expect, Path(temp)), indent=2))


if __name__ == "__main__":
    main()
