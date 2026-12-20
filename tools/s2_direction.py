"""Separate S2 wiring experiment. Does not overwrite or certify the frozen M0' run."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tre_config import param
from benchmark.provenance import read, verified, require, digest
from benchmark.run_m0prime import EPISODES, load_episodes, splits, marker_pooled, marker_variant
from episode_contract.contact_b import COLUMN_NAMES
from forward_models.analytic_ab import AnalyticABBaseline
from forward_models.l3_models import ResidualABModel

def resolve_direction(meta):
    scenario=meta.get("source_layer1",{}).get("scenario",{})
    if scenario.get("program_type")!="ball_stroke":
        raise ValueError("expected a ball stroke record")
    raw=scenario.get("direction_world")
    v=np.asarray(raw,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or abs(v[2])>1e-12 or np.linalg.norm(v)<1e-12:
        raise ValueError("invalid world direction")
    unit=v/np.linalg.norm(v)
    if "stroke_direction_world" in meta and not np.allclose(meta["stroke_direction_world"],unit,atol=1e-12,rtol=0):
        raise ValueError("ambiguous world direction")
    return unit


class DirectedBaseline(AnalyticABBaseline):
    def _record(self, query):
        frames,grid,meta=super()._record(query)
        if query.action_type=="stroke":
            meta=dict(meta,stroke_direction_world=resolve_direction(meta))
        return frames,grid,meta


def body_check(query, predicted, frames):
    R=Rotation.from_quat(query.pose_body[:,3:],scalar_first=True).as_matrix()
    basis=np.stack([np.column_stack([frames[f"{key}_{a}"] for a in "xyz"])
                    for key in ["normal_contact","t1","t2"]],axis=2)
    keep=np.isfinite(predicted.fn)
    world=np.einsum("tij,tj->ti",basis[keep],predicted.force_contact_n[keep])
    expected=np.einsum("tji,tj->ti",R[keep],world)
    return float(np.abs(expected-predicted.force_body_n[keep]).max())


def main():
    fp=verified(EPISODES)
    train,test=splits(load_episodes())["heldout_material"]
    require(len(train)==param("matrix.split_sizes")["heldout_material"][0] and len(test)==param("matrix.split_sizes")["heldout_material"][1],"unexpected split")
    base=DirectedBaseline()
    original=AnalyticABBaseline()
    train_checks=[]
    for ep in train:
        if ep.a.material_id!=param("materials.reference") or ep.action_type!="stroke":
            continue
        q=ep.query()
        d=Path(q.field_ref["record_dir_resolved"])
        direction=resolve_direction(read(d/"contact_field.json"))
        require(np.allclose(read(d/"world.json")["stroke_direction_world"],direction),"L1/L2 direction disagreement")
        fr,grid,meta=base._record(q)
        old=original.predict(q)
        prediction=base.predict(q)
        slide=q.b[:,COLUMN_NAMES.index("tangential_sliding")].astype(bool) & (prediction.fn>0)
        require(slide.any(),"no sliding rows")
        R=Rotation.from_quat(q.pose_body[:,3:],scalar_first=True).as_matrix()
        t=np.column_stack([fr[f"normal_contact_{a}"] for a in "xyz"])
        tangent=direction-(t@direction)[:,None]*t
        force=np.einsum("tij,tj->ti",R,prediction.force_body_n)
        require(np.all(np.einsum("ti,ti->t",force[slide],tangent[slide])<0),"friction assists motion")
        require(body_check(q,prediction,fr)<1e-10,"analytic body/contact mismatch")
        train_checks.append(dict(name=ep.episode_id,sliding=int(slide.sum()),
            before_tangent=float(np.max(abs(old.force_contact_n[slide,1:]))),
            after_tangent=float(np.max(abs(prediction.force_contact_n[slide,1:])))))
    require(len(train_checks)==param("matrix.record_counts")[1],"training diagnostics incomplete")
    print("training checks passed",len(train_checks),flush=True)
    cand=ResidualABModel()
    cand.base=base
    cand.fit(train)
    stroke=[e for e in test if e.action_type=="stroke"]
    press=[e for e in test if e.action_type=="press"]

    def switch(**changes):
        result=marker_variant(cand,**changes)
        result.base=base
        return result

    e=next(ep for ep in train if ep.action_type=="press" and ep.a.material_id==param("materials.reference"))
    q=e.query()
    fr,_,_=base._record(q)
    predicted=cand.predict(q)
    discrepancy=body_check(q,predicted,fr)
    ref=base.predict(q)
    require(np.array_equal(predicted.marker_disp_px,ref.marker_disp_px,equal_nan=True),
            "press correction should be inert")
    print("fit complete",flush=True)
    report=dict(schema="s2-direction-diagnostic/v1", evidence="diagnostic_only",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                matrix=fp["sha256"], k=cand.marker_k, train_checks=train_checks,
                train_press_body_consistency_max_n=discrepancy,
                stroke_px=dict(analytic=marker_pooled(base,stroke), residual=marker_pooled(cand,stroke),
                    zero=marker_pooled(switch(w_marker=None,marker_use_constant=False),stroke),
                    constant=marker_pooled(switch(marker_use_constant=True),stroke)),
                press_px=marker_pooled(cand,press),
                forced_press_px=marker_pooled(switch(marker_on_any_action=True),press))
    s=report["stroke_px"]
    report["g11_diagnostic"]=s["residual"]<=param("validation.stroke_px") and s["constant"]>param("validation.stroke_px") and s["zero"]>=param("validation.restore_ratio")*s["analytic"]
    report["g12_diagnostic"]=report["press_px"]<=param("validation.press_px") and report["forced_press_px"]>param("validation.press_px")
    require(verified(EPISODES)==fp,"matrix changed")
    print(report["stroke_px"],report["press_px"],report["g11_diagnostic"],report["g12_diagnostic"])
    report["digest"]=digest(report)
    out=ROOT/"experiments/s2/direction.json"
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
