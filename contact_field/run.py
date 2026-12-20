"""Compute and record geometric contact fields from simulated or recorded poses."""

from __future__ import annotations

from tre_config import param

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from world.fingertip import FingertipModel
from world.run import OUT_ROOT, PressWorld, WorldRecord, add_scenario_args, scenario_from_args
from world.scenarios import BallPressScenario, PressProgram, ball_matrix, classic_matrix

from .camera import FisheyeCamera
from .field import SCHEMA, ContactFieldEngine, PatchTracker
from .grid import SurfaceGrid, build_grid
from .objects import HalfSpace, Sphere


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angular_velocity(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """World-frame angular velocity from a quaternion sequence (finite difference)."""
    omega = np.zeros((len(t), 3))
    for i in range(1, len(t)):
        dR = quat_to_matrix(q[i]) @ quat_to_matrix(q[i - 1]).T
        angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        if angle > 1e-12:
            axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(angle))
            omega[i] = axis * angle / (t[i] - t[i - 1])
    return omega


SPARSE_KEYS = ("frame", "pixel", "depth_m", "normal_obj_world", "vt_world_mps", "vn_mps", "patch_id")
AGGREGATE_KEYS = ("area_m2", "footprint_m2", "max_depth_m", "centroid_world_m", "n_contact", "touches_view_edge",
                  "compute_ms")


@dataclass
class FieldRecord:
    metadata: dict
    grid: SurfaceGrid
    frame: np.ndarray
    pixel: np.ndarray
    depth_m: np.ndarray
    normal_obj_world: np.ndarray
    vt_world_mps: np.ndarray
    patch_id: np.ndarray
    area_m2: np.ndarray
    footprint_m2: np.ndarray
    max_depth_m: np.ndarray
    centroid_world_m: np.ndarray
    n_contact: np.ndarray
    touches_view_edge: np.ndarray
    compute_ms: np.ndarray
    vn_mps: np.ndarray | None = None
    tables: dict | None = None


    @property
    def normal_world(self) -> np.ndarray:
        return self.normal_obj_world

    @property
    def slip_mps(self) -> np.ndarray:
        return self.vt_world_mps

    def dense_depth(self, i: int) -> np.ndarray:
        H, W = self.grid.shape
        img = np.zeros(H * W)
        sel = self.frame == i
        img[self.pixel[sel]] = self.depth_m[sel]
        return img.reshape(H, W)

    def save(self, directory: Path) -> Path:
        from .summary import table_arrays, write_tables

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "contact_field.json").write_text(json.dumps(self.metadata, indent=2, ensure_ascii=False,
                                                                 default=_json_default), encoding="utf-8")
        arrays = {k: getattr(self, k) for k in SPARSE_KEYS + AGGREGATE_KEYS if getattr(self, k) is not None}
        arrays.update(embedded_grid_arrays(self.grid))
        if self.tables is not None:
            arrays.update(table_arrays(self.tables))
            write_tables(directory, self.tables)
        np.savez_compressed(directory / "contact_field.npz", **arrays)
        return directory


def _json_default(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def embedded_grid_arrays(grid: SurfaceGrid) -> dict:
    """The surface grid inside the record: points, normals, areas, validity,
    static gel curvature and full-resolution (u, v) of every pixel."""
    from .curvature import gel_curvature_map
    from .points import to_full_res_uv

    H, W = grid.shape
    cmap = gel_curvature_map(grid)
    uv = to_full_res_uv(grid, np.arange(H * W)).reshape(H, W, 2)
    return {"grid_points_body_m": grid.points_m, "grid_normals_body": grid.normals, "grid_areas_m2": grid.areas_m2,
            "grid_valid": grid.valid, "grid_kappa_gel": cmap["kappa"], "grid_kappa_dir1_body": cmap["dir1_body"],
            "grid_kappa_n_points": cmap["n_points"], "grid_uv_full": uv}


_GEL_VERTICES = {}


def _default_gel_vertices() -> np.ndarray:
    if "v" not in _GEL_VERTICES:
        _GEL_VERTICES["v"] = FingertipModel().vertices_m("gel")
    return _GEL_VERTICES["v"]


def compute_record(world_record: WorldRecord, grid: SurfaceGrid, obj=HalfSpace(), *,
                   gel_vertices_body: np.ndarray | None = None, quantities: bool = True) -> FieldRecord:
    """Layer 2 for one layer 1 record: the per-pixel field, then (``quantities``) the frame and
    patch tables from the same poses and the gel mesh vertices."""
    engine = ContactFieldEngine(grid, obj)
    tracker = PatchTracker()
    T = len(world_record.t_s)
    omega = angular_velocity(world_record.fingertip_quat_wxyz, world_record.t_s)
    pixel_area = grid.areas_m2
    sparse = {k: [] for k in ("frame", "pixel", "depth", "normal", "slip", "patch", "vn")}
    agg = {k: np.zeros(T) for k in ("area", "foot", "maxd", "n", "edge", "ms")}
    centroid = np.full((T, 3), np.nan)
    for i in range(T):
        R = quat_to_matrix(world_record.fingertip_quat_wxyz[i])
        start = time.perf_counter()
        f = engine.compute(R, world_record.fingertip_pos_m[i], world_record.fingertip_vel_mps[i], omega[i])
        ids = tracker.update(i, f, pixel_area)
        agg["ms"][i] = (time.perf_counter() - start) * 1e3
        flat = np.flatnonzero(f.mask.ravel())
        sparse["frame"].append(np.full(flat.size, i, np.int32))
        sparse["pixel"].append(flat.astype(np.int32))
        sparse["depth"].append(f.depth_m.ravel()[flat].astype(np.float32))
        sparse["normal"].append(f.normal_obj_world.astype(np.float32))
        sparse["slip"].append(f.vt_world_mps.astype(np.float32))
        sparse["patch"].append(ids.ravel()[flat].astype(np.int32))
        sparse["vn"].append(f.vn_mps.astype(np.float32))
        agg["area"][i], agg["foot"][i], agg["maxd"][i] = f.area_m2, f.footprint_m2, f.max_depth_m
        agg["n"][i], agg["edge"][i] = f.n_contact, f.touches_view_edge
        centroid[i] = f.centroid_world_m
    episodes = [asdict(p) for p in tracker.finish()]
    variant = grid.meta.get("fingertip_variant")
    w_variant = world_record.metadata.get("fingertip_variant")
    if variant is not None and w_variant is not None and variant != w_variant:
        raise ValueError(f"layer 1 record was built with fingertip variant {w_variant} but the grid with {variant}")
    metadata = {
        "schema": SCHEMA,
        "layer": 2,
        "fingertip_variant": variant,
        "source_layer1": {k: world_record.metadata[k] for k in ("schema", "scenario", "contact_angle_deg",
                                                                "valid", "warnings", "frames")},
        "grid": grid.meta,
        "object": obj.to_dict(),
        "depth_definition": "nominal penetration of the undeformed gel point into the object along the "
                            "object's outward normal; geometry only, no deformation",
        "area_definitions": {"area_m2": "gel surface area inside the object",
                             "footprint_m2": "that area projected onto the object surface"},
        "view_edge_note": "touches_view_edge = contact reaches the edge of the camera view; "
                          "areas are then lower bounds",
        "episodes": episodes,
        "frames": T,
    }

    def cat(key, dtype, shape):
        parts = sparse[key]
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(shape, dtype)

    record = FieldRecord(metadata, grid, cat("frame", np.int32, (0,)), cat("pixel", np.int32, (0,)),
                         cat("depth", np.float32, (0,)), cat("normal", np.float32, (0, 3)),
                         cat("slip", np.float32, (0, 3)), cat("patch", np.int32, (0,)),
                         agg["area"], agg["foot"], agg["maxd"], centroid, agg["n"].astype(np.int32),
                         agg["edge"].astype(bool), agg["ms"], cat("vn", np.float32, (0,)))
    if quantities:
        from .summary import record_metadata, summarize

        V = _default_gel_vertices() if gel_vertices_body is None else gel_vertices_body
        record.tables = summarize(world_record, record, V, obj)
        metadata.update(record_metadata())
    return record


def default_grid(binning: int = param("geometry.grid.binning")) -> SurfaceGrid:
    camera = FisheyeCamera()
    return build_grid(camera.downsampled(binning) if binning > 1 else camera)


def run_scenario(scenario, grid: SurfaceGrid, fingertip: FingertipModel | None = None):
    from world.scenarios import BallStrokeScenario

    if isinstance(scenario, BallStrokeScenario):
        from world.run import BallStrokeWorld

        world = BallStrokeWorld(scenario, fingertip)
        world_record = world.run()
        return world, world_record, compute_record(world_record, grid, Sphere.from_ball(scenario.ball),
                                                   gel_vertices_body=world.fingertip.vertices_m("gel"))
    if isinstance(scenario, BallPressScenario):
        from world.run import BallPressWorld

        world = BallPressWorld(scenario, fingertip)
        world_record = world.run()
        return world, world_record, compute_record(world_record, grid, Sphere.from_ball(scenario.ball),
                                                   gel_vertices_body=world.fingertip.vertices_m("gel"))
    world = PressWorld(scenario, fingertip)
    world_record = world.run()
    return world, world_record, compute_record(world_record, grid,
                                               gel_vertices_body=world.fingertip.vertices_m("gel"))


def object_from_world_metadata(meta: dict):
    """The object a saved layer 1 record was made against (plate unless it says ball / sphere)."""
    sc = meta.get("scenario", {})
    if sc.get("object") == "ball":
        b = sc["ball"]
        return Sphere(b["ball_id"], tuple(b["centre_world_m"]), b["radius_m"])
    obj = sc.get("object")
    if isinstance(obj, dict) and obj.get("type") == "sphere":
        return Sphere(obj["object_id"], tuple(obj["center"]), obj["radius"], tuple(obj["velocity_mps"]))
    if isinstance(obj, dict) and obj.get("type") == "half_space":
        return HalfSpace(obj["object_id"], tuple(obj["point"]), tuple(obj["normal"]), tuple(obj["velocity_mps"]))
    return HalfSpace()


def _from_world(directory: Path, grid: SurfaceGrid, overwrite: bool = False) -> int:
    import sys

    from world.pose_driven import load_world_record

    if (directory / "contact_field.json").exists() and not overwrite:
        print(f"{directory}: a contact_field record exists; refusing to overwrite it (use --overwrite)",
              file=sys.stderr)
        return 1
    world_record = load_world_record(directory)
    obj = object_from_world_metadata(world_record.metadata)
    field = compute_record(world_record, grid, obj)
    field.save(directory)
    fr = field.tables["frames"]
    on = np.flatnonzero(fr["event_onset"])
    print(f"{directory.name}: layer 2 only, {len(world_record.t_s)} frames (input timestamps), object "
          f"{obj.to_dict()['type']}, onset frames {on.tolist()}, contact frames {int(fr['contact_visible'].sum())}")
    return 0


def main(argv=None) -> int:
    from .acceptance import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    add_scenario_args(parser)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--ball", action="store_true", help="press the configured sphere")
    parser.add_argument("--binning", type=int, default=param("geometry.grid.binning"), help="pixel binning factor")
    parser.add_argument("--from-world", type=Path, default=None,
                        help="run layer 2 only, on the layer 1 record saved in this directory")
    parser.add_argument("--overwrite", action="store_true",
                        help="with --from-world: replace an existing contact_field record in that directory")
    args = parser.parse_args(argv)
    grid = default_grid(args.binning)
    if args.from_world is not None:
        return _from_world(args.from_world, grid, args.overwrite)
    if args.ball:
        scenarios = ball_matrix() if args.matrix else [BallPressScenario(
            args.angle, PressProgram(depth_m=args.depth * 1e-3, press_rate_mps=args.rate * 1e-3))]
    else:
        scenarios = classic_matrix() if args.matrix else [scenario_from_args(args)]
    from world.trajectory import PHASES

    from .acceptance_quantities import evaluate_quantities

    fingertip = None
    for scenario in scenarios:
        world, world_record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        if args.ball:
            from .acceptance_sphere import evaluate_sphere

            obj = Sphere.from_ball(scenario.ball)
            field.metadata["acceptance"] = evaluate_sphere(world, world_record, field)
            out = OUT_ROOT / "ball" / scenario.name
        else:
            obj = HalfSpace()
            field.metadata["acceptance"] = evaluate(world, world_record, field)
            out = OUT_ROOT / ("matrix" if args.matrix else "") / scenario.name
        q = evaluate_quantities(world, world_record, field, field.tables, obj, PHASES)
        field.metadata["acceptance_quantities"] = q
        world_record.save(out)
        field.save(out)
        acc = field.metadata["acceptance"]
        failed = [g for g, r in acc["gates"].items() if r["status"] == "fail"] + \
                 [g for g, r in q["gates"].items() if r["status"] == "fail"]
        print(f"{scenario.name:22s} layer1 valid={world_record.metadata['valid']!s:5s} "
              f"gates {acc['passed']}/{acc['applicable']}  quantity gates {q['passed']}/{q['applicable']}  "
              f"{', '.join(failed) or 'no failures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
