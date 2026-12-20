"""Read the fixed local wire format, retaining missing rows and the native clocks."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


HEADERS = {
    "pose": "t_s,x_m,y_m,z_m,qw,qx,qy,qz,valid",
    "force": "t_s,fx_n,fy_n,fz_n,valid",
    "points": "t_s,point_id,dx_m,dy_m,observed,reference_id",
}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def _finite(value):
    try:
        number = float(value)
    except ValueError:
        raise ValueError("Expected a numeric field") from None
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def parse_json(content):
    return json.loads(content.decode("utf-8-sig"), object_pairs_hook=_unique,
                      parse_constant=_finite, parse_float=_finite)


def _text(value, key):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"Expected non-empty text for {key}")


def _number(value, key, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"Invalid or missing {key}")


def _mapping(obj, key):
    if not isinstance(obj.get(key), dict):
        raise ValueError(f"Expected an object for {key}")
    return obj[key]


def _validate_manifest(spec):
    if not isinstance(spec, dict) or spec.get("schema") != "tre-session/1":
        raise ValueError("Expected tre-session/1")
    for key in ("session_id", "program_id"):
        _text(spec.get(key), key)
    if spec.get("source") not in ("synthetic", "measured"):
        raise ValueError("Unknown source")
    for key in ("local_use_confirmed", "actual_pose", "independent_force"):
        if spec.get(key) is not True:
            raise ValueError(f"Session requires {key}")
    if type(spec.get("has_points")) is not bool:
        raise ValueError("Expected a Boolean has_points")
    clocks, gaps = _mapping(spec, "clocks"), _mapping(spec, "max_gap_s")
    for name in HEADERS:
        clock = _mapping(clocks, name)
        _number(clock.get("scale"), f"{name} scale", positive=True)
        _number(clock.get("offset_s"), f"{name} offset_s")
        _text(clock.get("basis"), f"{name} clock basis")
        _number(gaps.get(name), f"{name} max_gap_s", positive=True)
    hold = _mapping(spec, "hold")
    _number(hold.get("contact_z_m"), "hold.contact_z_m")
    for key in ("velocity_mps", "drift_m", "min_s"):
        _number(hold.get(key), f"hold.{key}", positive=True)


def _read(path, hashes):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local regular file for {path.name}")
    data = path.read_bytes()
    hashes[path.name] = hashlib.sha256(data).hexdigest()
    return data


def _rows(data, stream):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = HEADERS[stream].split(",")
    try:
        if next(reader, None) != header:
            raise ValueError(f"Invalid header in {stream}.csv")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{stream}.csv row {reader.line_num} has the wrong column count")
            yield row
    except csv.Error as error:
        raise ValueError(f"Bad CSV in {stream}.csv row {reader.line_num}") from error


def _stream(data, name, clock):
    times, values, flags, ids, refs = [], [], [], [], []
    points = name == "points"
    seen = set()
    for line, row in enumerate(_rows(data, name), start=2):
        try:
            t = _finite(row[0])
            if times and (t < times[-1] or (not points and t == times[-1])):
                raise ValueError("Invalid timestamp order")
            flag = row[-2] if points else row[-1]
            if flag not in ("0", "1"):
                raise ValueError("Expected a binary flag")
            valid = flag == "1"
            if points:
                key, ref = row[1], row[-1]
                _text(key, "point_id")
                if valid or ref:
                    _text(ref, "reference_id")
                if key != key.strip() or (key.lstrip("+-").isdecimal() and int(key) <= 0):
                    raise ValueError("Invalid point_id")
                if not times or t != times[-1]:
                    seen.clear()
                if key in seen:
                    raise ValueError("Repeated point at the same time")
                seen.add(key)
                ids.append(key)
                refs.append(ref)
            cells = row[2:4] if points else row[1:-1]
            if name == "force" and bool(cells[0]) != bool(cells[1]):
                raise ValueError("fx_n and fy_n must be supplied or omitted together")
            for index, cell in enumerate(cells):
                if valid and not cell and not (name == "force" and index < 2):
                    raise ValueError("Missing value on a valid row")
            values.append([_finite(cell) if cell else np.nan for cell in cells])
            flags.append(valid)
            times.append(t)
        except ValueError as error:
            raise ValueError(f"{name}.csv row {line}: {error}") from error
    if not times:
        raise ValueError(f"Empty {name}.csv")
    raw, x, valid = np.array(times), np.array(values), np.array(flags)
    x[~valid] = np.nan
    if name == "pose" and not np.allclose(np.linalg.norm(x[valid, 3:], axis=1), 1):
        raise ValueError("Expected unit body-to-world quaternions")
    with np.errstate(over="raise", invalid="raise"):
        try:
            common = raw * clock["scale"] + clock["offset_s"]
            if not np.isfinite(common).all() or np.any((np.diff(raw) > 0) & (np.diff(common) <= 0)):
                raise ValueError(f"Clock mapping loses {name} timestamps")
        except FloatingPointError as error:
            raise ValueError(f"Invalid {name} clock range") from error
    if name == "pose":
        return dict(pose_clock_s=raw, pose_t_s=common, pose_raw_valid=valid,
                    pose_pos_m=x[:, :3], pose_quat_wxyz=x[:, 3:])
    if name == "force":
        return dict(force_clock_s=raw, t_s=common, force_valid=valid,
                    fx_n=x[:, 0], fy_n=x[:, 1], fz_n=x[:, 2], lateral_valid=np.isfinite(x[:, 0]))
    return dict(point_clock_s=raw, point_t_s=common, point_id=np.array(ids),
                reference_id=np.array(refs), point_disp_m=x, point_observed=valid)


def read_inputs(manifest):
    path = Path(manifest)
    hashes = {}
    spec = parse_json(_read(path, hashes))
    _validate_manifest(spec)
    arrays = {}
    for name in HEADERS:
        stream = path.with_name(name + ".csv")
        if name == "points" and not spec["has_points"]:
            if stream.exists():
                raise ValueError("Unexpected points.csv for a force-only manifest")
            continue
        arrays.update(_stream(_read(stream, hashes), name, spec["clocks"][name]))
    return spec, arrays, hashes
