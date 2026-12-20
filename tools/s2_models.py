"""S2 corrected predictors for the frozen matrix. No output labels enter these adapters."""
from tre_config import param
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from contact_field.replay import load_record
from forward_models.analytic_ab import _fit_frames
from forward_models.l3_models import ResidualABModel, UnloadScaled, COL
from tools.s2_direction import DirectedBaseline, resolve_direction


@lru_cache(maxsize=param("matrix.records"))
def _tables(path, content_hash):
    # The evaluation verifies the complete matrix before and after the run.
    # Retain only kinematic metadata and geometry shared by the material set.
    rec = load_record(Path(path))
    return rec.tables["frames"], rec.grid, rec.metadata


class AnalyticR2(DirectedBaseline):
    def _record(self, query):
        ref = query.field_ref
        path = ref.get("record_dir_resolved") or ref["record_dir"]
        frames, grid, meta = _tables(path, ref["content_hash"])
        if query.action_type == "stroke":
            meta = dict(meta, stroke_direction_world=resolve_direction(meta))
        return _fit_frames(frames,len(query.t_s)), grid, meta


def consistent_body(query, prediction, frames):
    """Apply the *final* contact-frame components once, in the correct frame."""
    contact = np.isfinite(prediction.fn)
    basis = np.stack([np.column_stack([frames[f"{k}_{a}"] for a in "xyz"])
                      for k in ("normal_contact","t1","t2")],axis=2)
    R = Rotation.from_quat(query.pose_body[:,3:],scalar_first=True).as_matrix()
    world = np.einsum("tij,tj->ti",basis[contact],prediction.force_contact_n[contact])
    body = np.zeros_like(prediction.force_body_n)
    body[contact] = np.einsum("tji,tj->ti",R[contact],world)
    return replace(prediction,force_body_n=body)


class ResidualR2(ResidualABModel):
    def __init__(self, **options):
        super().__init__(**options)
        self.base = AnalyticR2()

    def predict(self, query):
        return consistent_body(query, super().predict(query), self.base._record(query)[0])


class NoMemoryR2(ResidualR2):
    model_id = "sabotage_ignore_memory_a"
    role = "sabotage"

    def __init__(self):
        super().__init__(memory_off=True)


class UnloadR2(UnloadScaled):
    def __init__(self):
        self.base = AnalyticR2()

    def predict(self, query):
        baseline = self.base.predict(query)
        # A subpixel overlap at separation can have a nominal releasing state,
        # but no visible normal or contact components. Never scale NaN into Fb.
        release = (query.b[:,COL["normal_state_releasing"]].astype(bool)
                   & query.b[:,COL["contact_present"]].astype(bool)
                   & np.isfinite(baseline.fn))
        fc = baseline.force_contact_n.copy()
        fc[release,0] *= param("validation.release_factor")
        return consistent_body(query, replace(baseline,force_contact_n=fc), self.base._record(query)[0])
