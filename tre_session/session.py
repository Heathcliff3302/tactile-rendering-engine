"""Local session artifacts. The report is the completion record for an import."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .alignment import align
from .streams import parse_json, read_inputs


def _digest(report):
    text = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def import_session(manifest: str | Path, out: str | Path) -> dict:
    """Read the input bytes once and create a new external directory, never replacing a run."""
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise FileExistsError("Refusing to overwrite the output directory")
    out = out.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Choose an output directory outside the checkout")
    spec, arrays, hashes = read_inputs(manifest)
    with np.errstate(over="raise", invalid="raise"):
        try:
            summary = align(arrays, spec)
        except FloatingPointError as error:
            raise ValueError("Input outside the supported numeric range") from error
    report = {key: spec[key] for key in ("source", "session_id", "program_id", "local_use_confirmed",
                                         "actual_pose", "independent_force", "has_points",
                                         "clocks", "max_gap_s", "hold")}
    report.update(schema="tre-session-report/1", input_schema=spec["schema"], input_sha256=hashes, **summary)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "aligned.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    report["aligned_sha256"] = hashlib.sha256((out / "aligned.npz").read_bytes()).hexdigest()
    report["report_sha256"] = _digest(report)
    with (out / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    return report


def _verified(directory):
    root = Path(directory)
    report = parse_json((root / "report.json").read_bytes())
    if not isinstance(report, dict) or report.get("schema") != "tre-session-report/1":
        raise ValueError("Unknown session report")
    if report.get("report_sha256") != _digest({k: v for k, v in report.items() if k != "report_sha256"}):
        raise ValueError("Session report changed")
    data = (root / "aligned.npz").read_bytes()
    if report.get("aligned_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("Session arrays changed")
    return report, io.BytesIO(data)


def load_session(directory: str | Path) -> tuple[dict, dict]:
    """Check both stored digests before returning the report and numeric or Unicode arrays."""
    report, data = _verified(directory)
    with np.load(data, allow_pickle=False) as z:
        return report, {k: z[k] for k in z.files}


def pose_segments(directory: str | Path):
    """Yield (segment, common time, position, orientation) without unpacking any labels."""
    _, data = _verified(directory)
    with np.load(data, allow_pickle=False) as z:
        segment = z["pose_raw_segment"]
        t, pos, quat = z["pose_t_s"], z["pose_pos_m"], z["pose_quat_wxyz"]
    boundaries = np.flatnonzero(np.diff(segment)) + 1
    for rows in np.split(np.arange(len(t)), boundaries):
        number = int(segment[rows[0]])
        if number:
            yield number, t[rows], pos[rows], quat[rows]


def replay_segments(directory: str | Path, *, obj, grid, fingertip):
    """Run L1 and L2 independently on each raw segment with enough samples for velocity."""
    from contact_field.run import compute_record
    from world.pose_driven import world_record_from_pose_stream

    for number, t, pos, quat in pose_segments(directory):
        if len(t) < 2:
            continue
        world = world_record_from_pose_stream(t, pos, quat, obj, fingertip, source="tre-session/1")
        if not world.metadata["valid"]:
            raise ValueError(f"Invalid geometry for pose segment {number}")
        field = compute_record(world, grid, obj, gel_vertices_body=fingertip.vertices_m("gel"))
        yield number, world, field
