"""G9 signed errors, using the frozen analytic baseline and the configured intervention."""
from pathlib import Path
from collections import defaultdict
import json
import sys

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tre_config import param
from benchmark.run_m0prime import EPISODES, REPORT, HELDOUT_MATERIALS
from benchmark.provenance import require, read, bind, verified, digest
from benchmark.l3_metrics import state_mask
from episode_contract import EpisodeV2
from tools.s2_models import AnalyticR2
from tools.s2_score import version


def main():
    fp=verified(EPISODES)
    report=bind(read(REPORT),fp)
    require(report["revision"]==digest([fp,version()]), "wrong scoring version")
    baseline=AnalyticR2()
    groups=defaultdict(list)
    for d in sorted(EPISODES.iterdir()):
        ep=EpisodeV2.load(d,verify_record=False)
        pred=baseline.predict(ep.query())
        mask=state_mask(ep,"releasing") & np.isfinite(ep.out.fn) & np.isfinite(pred.fn)
        err=np.column_stack([pred.fn[mask]-ep.out.fn[mask], param("validation.release_factor")*pred.fn[mask]-ep.out.fn[mask]])
        if ep.a.material_id in HELDOUT_MATERIALS:
            groups["heldout_reproduction"].append(err)
        else:
            groups["train"].append(err)
            for key in ("rate_mps","depth_m","action"):
                groups[key+"="+str(ep.tags[key])].append(err)
            groups["material="+ep.a.material_id].append(err)

    result={}
    for name,blocks in groups.items():
        error=np.concatenate(blocks)
        result[name]=dict(episodes=len(blocks),frames=len(error),
            signed_mean_n=error.mean(axis=0).tolist(),sse_n2=(error**2).sum(axis=0).tolist(),
            rmse_n=np.sqrt(np.mean(error**2,axis=0)).tolist())
    measured=result["heldout_reproduction"]["rmse_n"]
    expect=[report["results"]["analytic_ab_v1"]["fn_releasing_rmse_n"],
            report["results"]["synthetic_oracle_v3"]["fn_releasing_rmse_n"]*
            report["wiring"]["unload_to_oracle_ratio"]]
    require(np.allclose(measured,expect,rtol=0,atol=1e-10),"G9 reproduction mismatch")
    out=dict(source_report=report["result_digest"],columns=["analytic","scaled_release"],
             sign="prediction - synthetic target",groups=result)
    (root/"experiments/s2/g9-bias.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    print(result["train"],result["heldout_reproduction"])


if __name__=="__main__":
    main()
