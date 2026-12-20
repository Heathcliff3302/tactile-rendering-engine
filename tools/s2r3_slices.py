"""Post-run G11 breakdown. Fixed hyperparameters, no model selection or writes to reports."""
from pathlib import Path
import json
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tre_config import param
from benchmark.provenance import read, digest, verified, bind, require
from benchmark.run_m0prime import EPISODES, HELDOUT_MATERIALS
from benchmark.l3_metrics import contact_mask
from episode_contract import EpisodeV2
from tools.s2r3_models import ResidualR3, fixed_optics
from tools.s2r3_score import REPORT, OUT, version, selection_for
from benchmark.l3_metrics import COL


def fit_data(paths):
    for d in paths:
        yield EpisodeV2.load(d, verify_record=False)


@fixed_optics()
def main():
    fp=verified(EPISODES)
    report=bind(read(REPORT),fp)
    choice=selection_for(version())
    require(report["scoring_files"]==version() and report["selection_digest"]==choice["digest"]
            and report["revision"]==digest([fp,version(),choice["digest"]]), "scoring drift")
    train,test=[],[]
    missing=contact=0
    for d in sorted(EPISODES.iterdir()):
        md=read(d/"episode.json")
        if md["action_type"] != "stroke":
            continue
        with np.load(d/"arrays.npz", allow_pickle=False) as z:
            active=z["b"][:,COL["contact_present"]].astype(bool)
            cols=[COL[k] for k in ("vt_speed_mps","r_eq_m","indentation_nominal_m")]
            contact+=int(active.sum())
            missing+=int((~z["b_available"][active][:,cols].all(1)).sum())
        if md["a"]["material_id"] not in HELDOUT_MATERIALS:
            train.append(d)
        else:
            test.append(d)
    require(len(train)==param("matrix.training_strokes") and len(test)==param("matrix.test_strokes") and missing==0,"split changed or input missing")
    # Marker-only reproduction. R3 PCA and coefficient regression both use strokes only.
    # Fn is never scored in this diagnostic. Check both aggregates against full training.
    m=ResidualR3(choice["selected"])
    m.fit(fit_data(train))
    rows=[]
    for d in test:
        ep=EpisodeV2.load(d)
        mask=contact_mask(ep)[:,None] & ep.out.marker_valid
        row=dict(episode=ep.episode_id, material=ep.a.material_id, rate=ep.tags["rate_mps"])
        for name,model in (("analytic",m.base),("residual",m)):
            err=(model.predict(ep.query()).marker_disp_px-ep.out.marker_disp_px)[mask]
            row[name]=float(np.sum(err**2))
            row["components"]=int(err.size)
        rows.append(row)
    def pool(group):
        return {key:float(np.sqrt(sum(r[key] for r in group)/sum(r["components"] for r in group)))
                for key in ["analytic","residual"]}
    totals=pool(rows)
    by_material={k:pool([r for r in rows if r["material"]==k]) for k in HELDOUT_MATERIALS}
    require(verified(EPISODES)==fp and report==read(REPORT),"source drift")
    require(abs(totals["residual"]-report["marker"]["stroke"]["candidate"])<1e-9 and
            abs(totals["analytic"]-report["marker"]["stroke"]["baseline"])<1e-9,"pooled scores differ")
    out=dict(classification="diagnostic after evaluation",units="px",totals=totals,by_material=by_material,
             worst=max(rows,key=lambda r:r["residual"]/r["components"])["episode"],squared_errors=rows,
             contact=contact, missing=missing, source_report=report["result_digest"])
    (OUT/"g11-breakdown.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    print(by_material)


if __name__=="__main__":
    main()
