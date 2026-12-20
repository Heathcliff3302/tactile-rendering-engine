"""Independent analytic area and force direction checks using the standard sphere fixture."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/"tests")]
from tre_config import param
from test_contact_field import _uv_sphere, _write_stl
from test_l2_sphere import _g23_slope
from contact_field.camera import FisheyeCamera, camera_frame_body
from contact_field.field import ContactFieldEngine
from contact_field.grid import build_grid
from contact_field.objects import HalfSpace
from contact_field.reference import sphere_cap, two_sphere_cap
from world.fingertip import FingertipModel, PARTS


def measure(directory):
    origin,basis = camera_frame_body()
    axis = basis[:,2]
    centre = origin + param("anchor.offset_mm")*axis
    radius = param("anchor.radius_m")
    for part in PARTS["rigid"]:
        _write_stl(directory / (part+".stl"), _uv_sphere(np.full(3,param("anchor.dummy_center_mm")),param("anchor.dummy_radius_mm"),n=param("anchor.dummy_segments")))
    _write_stl(directory / (PARTS["gel"][0]+".stl"), _uv_sphere(centre,radius * 1e3,n=param("anchor.segments")))
    rows = {}
    for b in param("anchor.binnings"):
        grid = build_grid(FisheyeCamera().downsampled(b),FingertipModel(asset_dir=directory),use_cache=False)
        slope, delta, edge = _g23_slope((grid,centre*1e-3,axis),lambda d:two_sphere_cap(radius,param("anchor.object_radius_m"),d))
        samples = {}
        for depth in param("anchor.depths_mm"):
            point = (centre + (radius * 1e3-depth)*axis)*1e-3
            plane = HalfSpace(point=tuple(point),normal_vec=tuple(-axis))
            f = ContactFieldEngine(grid,plane).compute(np.eye(3),np.zeros(3))
            cap, footprint = sphere_cap(radius,depth*1e-3)
            samples[depth] = dict(cap_rel=f.area_m2/cap-1,footprint_rel=f.footprint_m2/footprint-1)
            if f.touches_view_edge:
                raise ValueError("truncated anchor")
        rows[str(grid.shape)] = dict(two_sphere_slope=slope,depth_max_rel=float(np.max(abs(delta))),
                                     edge=bool(edge), plane=samples)
    return rows


if __name__=="__main__":
    out = root/"experiments/s2"
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        rows = measure(Path(tmp))
    print(json.dumps(rows,indent=2))
    (out/"anchors.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    for r in rows.values():
        if (r["edge"] or abs(r["two_sphere_slope"]-1)>param("anchor.relative_tolerance") or
                any(abs(v)>param("anchor.relative_tolerance") for sample in r["plane"].values() for v in sample.values())):
            raise SystemExit(1)
