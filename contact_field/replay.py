"""Replay sparse geometric fields, validate stored tables and reconstruct depth."""

from __future__ import annotations

from tre_config import param

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world.run import OUT_ROOT

from .camera import FisheyeCamera
from .field import SCHEMA, SCHEMA_V1
from .grid import CACHE_DIR, SurfaceGrid
from .run import FieldRecord, quat_to_matrix
from .summary import read_tables, validate_tables

ARRAYS = ("frame", "pixel", "depth_m", "normal_obj_world", "vt_world_mps", "patch_id",
          "area_m2", "footprint_m2", "max_depth_m", "centroid_world_m",
          "n_contact", "touches_view_edge", "compute_ms")
V1_NAMES = {"normal_obj_world": "normal_world", "vt_world_mps": "slip_mps"}


# the sparse arrays and summation order; a dropped or altered pixel is far above them.
TOLERANCES = param("geometry.replay.tolerances")


def _camera_from_meta(cam: dict) -> FisheyeCamera:
    return FisheyeCamera(width=cam["width"], height=cam["height"], f_mm=cam["f_mm"], pitch_mm=cam["pitch_mm"],
                         k=tuple(cam["k"]), cx=cam["cx"], cy=cam["cy"], provenance=cam["provenance"],
                         source=cam["source"])


def grid_path(meta: dict) -> Path:
    g = meta["grid"]
    return CACHE_DIR / f"grid_{g['camera']['width']}x{g['camera']['height']}_{g['cache_key']}.npz"


def load_grid(meta: dict) -> SurfaceGrid:
    path = grid_path(meta)
    if not path.exists():
        raise FileNotFoundError(f"surface grid {path.name} named by the record is not in {CACHE_DIR}; rebuild it "
                                "with contact_field.grid.build_grid (ray casting only) before replaying")
    grid = SurfaceGrid.load(path, _camera_from_meta(meta["grid"]["camera"]))
    if grid.meta.get("cache_key") != meta["grid"]["cache_key"]:
        raise ValueError(f"grid cache key {grid.meta.get('cache_key')!r} != record {meta['grid']['cache_key']!r}")
    return grid


def _embedded_grid(meta: dict, z) -> SurfaceGrid:
    need = ("grid_points_body_m", "grid_normals_body", "grid_areas_m2", "grid_valid")
    missing = [k for k in need if k not in z.files]
    if missing:
        raise ValueError(f"v2 record lacks the embedded grid {missing}")
    return SurfaceGrid(_camera_from_meta(meta["grid"]["camera"]), z["grid_points_body_m"], z["grid_normals_body"],
                       z["grid_areas_m2"], z["grid_valid"], meta["grid"])


def _check_variant(meta: dict, directory: Path, v1: bool) -> None:
    """Verify the stored shape profile against the active configuration."""
    from world.variant import check_variant_ref

    ref = meta.get("fingertip_variant")
    if ref is None and v1:
        return
    check_variant_ref(ref, f"layer 2 record {directory.name}")
    g = meta.get("grid", {}).get("fingertip_variant")
    if g is not None and g != ref:
        raise ValueError(f"layer 2 record {directory.name}: grid variant {g} != record variant {ref}")


def load_record(directory: str | Path, grid: SurfaceGrid | None = None) -> FieldRecord:
    """Read contact_field.json + contact_field.npz (v2 or v1). Refuses a record that is malformed."""
    directory = Path(directory)
    meta = json.loads((directory / "contact_field.json").read_text(encoding="utf-8"))
    schema = meta.get("schema")
    if schema not in (SCHEMA, SCHEMA_V1):
        raise ValueError(f"unsupported schema {schema!r}, expected {SCHEMA!r} or {SCHEMA_V1!r}")
    v1 = schema == SCHEMA_V1
    _check_variant(meta, directory, v1)
    with np.load(directory / "contact_field.npz") as z:
        names = {k: (V1_NAMES.get(k, k) if v1 else k) for k in ARRAYS}
        missing = [names[k] for k in ARRAYS if names[k] not in z.files]
        if missing:
            raise ValueError(f"contact_field.npz lacks {missing}")
        arrays = {k: z[names[k]] for k in ARRAYS}
        vn = z["vn_mps"] if "vn_mps" in z.files else None
        if grid is None:
            grid = load_grid(meta) if v1 else _embedded_grid(meta, z)
        tables = None if v1 else read_tables({k: z[k] for k in z.files if k.startswith(("f_", "p_"))})
    T, K = int(meta["frames"]), arrays["frame"].shape[0]
    H, W = grid.shape
    for k in ("area_m2", "footprint_m2", "max_depth_m", "n_contact", "touches_view_edge", "compute_ms"):
        if arrays[k].shape != (T,):
            raise ValueError(f"{k} has shape {arrays[k].shape}, expected ({T},)")
    if arrays["centroid_world_m"].shape != (T, 3):
        raise ValueError(f"centroid_world_m has shape {arrays['centroid_world_m'].shape}")
    for k, shape in (("pixel", (K,)), ("depth_m", (K,)), ("patch_id", (K,)), ("normal_obj_world", (K, 3)),
                     ("vt_world_mps", (K, 3))):
        if arrays[k].shape != shape:
            raise ValueError(f"{k} has shape {arrays[k].shape}, expected {shape}")
    if vn is not None and vn.shape != (K,):
        raise ValueError(f"vn_mps has shape {vn.shape}, expected ({K},)")
    f, p = arrays["frame"], arrays["pixel"]
    if K:
        if f.min() < 0 or f.max() >= T or np.any(np.diff(f) < 0):
            raise ValueError("frame indices must be sorted and inside [0, frames)")
        if p.min() < 0 or p.max() >= H * W:
            raise ValueError("pixel index outside the grid")
        if not grid.valid.ravel()[p].all():
            raise ValueError("a contact pixel lies on an invalid grid pixel")
        if not np.all(arrays["depth_m"] > 0):
            raise ValueError("a stored contact pixel has depth <= 0")
    if tables is not None:
        if len(tables["frames"]["frame"]) != T:
            raise ValueError("frame table length differs from the record's frames")
        validate_tables(tables, directory)
    elif not v1:
        raise ValueError("v2 record lacks the frame / patch tables")
    return FieldRecord(meta, grid, **arrays, vn_mps=vn, tables=tables)


def load_world(directory: str | Path) -> dict:
    """The layer 1 arrays saved next to the record (time axis, pose, gap)."""
    with np.load(Path(directory) / "world.npz") as z:
        return {k: z[k] for k in z.files}


@dataclass
class ReplayFrame:
    index: int
    t_s: float | None
    depth_m: np.ndarray
    mask: np.ndarray               # (H, W) bool
    normal_obj_world: np.ndarray
    vt_world_mps: np.ndarray
    patch_id: np.ndarray
    area_m2: float
    footprint_m2: float
    max_depth_m: float
    centroid_world_m: np.ndarray
    n_contact: int
    touches_view_edge: bool
    quantities: dict | None = None


def _span(record: FieldRecord, i: int) -> slice:
    lo, hi = np.searchsorted(record.frame, [i, i + 1])
    return slice(int(lo), int(hi))


def replay_frame(record: FieldRecord, i: int, t_s: np.ndarray | None = None) -> ReplayFrame:
    T = record.area_m2.shape[0]
    if not 0 <= i < T:
        raise IndexError(f"frame {i} outside [0, {T})")
    H, W = record.grid.shape
    s = _span(record, i)
    pix = record.pixel[s]
    depth = np.zeros(H * W, np.float32)
    normal = np.full((H * W, 3), np.nan, np.float32)
    slip = np.full((H * W, 3), np.nan, np.float32)
    patch = np.zeros(H * W, np.int32)
    depth[pix], normal[pix], slip[pix], patch[pix] = (record.depth_m[s], record.normal_obj_world[s],
                                                      record.vt_world_mps[s], record.patch_id[s])
    return ReplayFrame(i, None if t_s is None else float(t_s[i]), depth.reshape(H, W),
                       (depth > 0).reshape(H, W), normal.reshape(H, W, 3), slip.reshape(H, W, 3),
                       patch.reshape(H, W), float(record.area_m2[i]), float(record.footprint_m2[i]),
                       float(record.max_depth_m[i]), record.centroid_world_m[i].copy(),
                       int(record.n_contact[i]), bool(record.touches_view_edge[i]),
                       None if record.tables is None else {c: v[i] for c, v in record.tables["frames"].items()})


def dense_depth_stack(record: FieldRecord) -> np.ndarray:
    """Dense depth maps ordered by frame, row and column."""
    T = record.area_m2.shape[0]
    H, W = record.grid.shape
    out = np.zeros((T, H * W), np.float32)
    out[record.frame, record.pixel] = record.depth_m
    return out.reshape(T, H, W)


def check_consistency(record: FieldRecord, world: dict | None = None) -> dict:
    """Recompute the aggregates from the sparse pixels; report the worst deviation of each."""
    T = record.area_m2.shape[0]
    areas = record.grid.areas_m2.ravel()
    n = np.bincount(record.frame, minlength=T)
    area = np.bincount(record.frame, weights=areas[record.pixel], minlength=T)
    maxd = np.zeros(T)
    np.maximum.at(maxd, record.frame, record.depth_m.astype(np.float64))
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30), initial=0.0))
    out = {
        "n_contact_mismatch_frames": int(np.sum(n != record.n_contact)),
        "area_max_rel_error": rel(area, record.area_m2),
        "max_depth_max_abs_error_m": float(np.max(np.abs(maxd - record.max_depth_m), initial=0.0)),
    }
    ids = set(np.unique(record.patch_id).tolist())
    episodes = {e["patch_id"] for e in record.metadata["episodes"]}
    out["patch_ids_match_episodes"] = ids == episodes
    if world is not None:
        n_body = record.grid.normals.reshape(-1, 3)
        R = np.stack([quat_to_matrix(q) for q in world["fingertip_quat_wxyz"]])
        gel_n = np.einsum("kij,kj->ki", R[record.frame], n_body[record.pixel])
        w = areas[record.pixel] * np.abs(np.einsum("ki,ki->k", gel_n, record.normal_obj_world.astype(np.float64)))
        out["footprint_max_rel_error"] = rel(np.bincount(record.frame, weights=w, minlength=T), record.footprint_m2)
    ok = (out["n_contact_mismatch_frames"] == 0 and out["area_max_rel_error"] <= TOLERANCES["area_rel"]
          and out["max_depth_max_abs_error_m"] <= TOLERANCES["max_depth_abs_m"] and out["patch_ids_match_episodes"]
          and out.get("footprint_max_rel_error", 0.0) <= TOLERANCES["footprint_rel"])
    out["consistent"] = bool(ok)
    return out


def _summary(directory: Path, frame: int | None) -> bool:
    record = load_record(directory)
    world = load_world(directory) if (directory / "world.npz").exists() else None
    check = check_consistency(record, world)
    T, (H, W) = record.area_m2.shape[0], record.grid.shape
    contact = record.n_contact > 0
    acc = record.metadata.get("acceptance", {})
    print(f"{directory.name:20s} frames {T}  grid {W}x{H}  contact frames {int(contact.sum())}  "
          f"view-edge frames {int(record.touches_view_edge.sum())}  peak area {record.area_m2.max() * 1e6:7.2f} mm2  "
          f"peak depth {record.max_depth_m.max() * 1e3:.3f} mm  sparse px {record.frame.size}  "
          f"stored gates {acc.get('passed')}/{acc.get('applicable')}  consistent {check['consistent']}")
    if not check["consistent"]:
        print("  ", json.dumps(check))
    if frame is not None:
        f = replay_frame(record, frame, None if world is None else world["t_s"])
        print(f"  frame {f.index}  t {f.t_s} s  n_contact {f.n_contact} (mask sum {int(f.mask.sum())})  "
              f"area {f.area_m2 * 1e6:.3f} mm2  footprint {f.footprint_m2 * 1e6:.3f} mm2  "
              f"max depth {f.max_depth_m * 1e3:.4f} mm (image max {float(f.depth_m.max()) * 1e3:.4f})  "
              f"view edge {f.touches_view_edge}  patch ids {sorted(set(np.unique(f.patch_id).tolist()) - {0})}")
        if f.quantities is not None:
            print("  " + _quantities_line(f.quantities))
    return check["consistent"]


def _quantities_line(q: dict) -> str:
    def num(c, scale=1.0, fmt=".3f"):
        v = q[c]
        return "null" if v is None or (isinstance(v, float) and np.isnan(v)) else format(float(v) * scale, fmt)

    return (f"quantities  state {q['state']}  normal {q['normal_state']}  tangential {q['tangential_state']}  "
            f"vn {num('vn_mps', 1e3, '.6f')} mm/s  |vt| {num('vt_speed_mps', 1e3, '.6f')} mm/s  "
            f"gap_mesh {num('gap_mesh_m', 1e3)} mm  indentation_nominal {num('indentation_nominal_m', 1e3)} mm  "
            f"contact point (u,v) ({num('contact_point_u', 1, '.2f')}, {num('contact_point_v', 1, '.2f')})  "
            f"kappa_gel ({num('kappa_gel_1', 1, '.1f')}, {num('kappa_gel_2', 1, '.1f')}) 1/m  "
            f"R_eq {num('r_eq_m', 1e3)} mm  footprint {num('footprint_m2', 1e6)} mm2  "
            f"ellipse {num('ellipse_a_m', 1e3)} x {num('ellipse_b_m', 1e3)} mm  ttc {num('ttc_s', 1, '.4f')} s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--matrix", action="store_true", help="every record under experiments/world/matrix")
    parser.add_argument("--frame", type=int, default=None)
    args = parser.parse_args(argv)
    if args.matrix:
        dirs = sorted(p.parent for p in (OUT_ROOT / "matrix").glob("*/contact_field.json"))
    elif args.directory is not None:
        dirs = [args.directory]
    else:
        parser.error("give a record directory or --matrix")
    if not dirs:
        print("no contact_field.json found; run python -m contact_field.run --matrix first", file=sys.stderr)
        return 1
    ok = [_summary(d, args.frame) for d in dirs]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
