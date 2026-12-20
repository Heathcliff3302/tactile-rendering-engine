"""Versioned scene geometry, projection and response reference. Default: generated dome."""

from __future__ import annotations

from tre_config import param, profile_path

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "tre-fingertip-variant/v1"
VARIANT_DIR: Path | None = None
DEFAULT_VARIANT = param("variant")["variant_id"]
ROLES = ("gel", "rigid", "inner_shell", "internal")


def canonical_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


@dataclass(frozen=True)
class FingertipVariant:
    variant_id: str
    data: dict
    content_hash: str
    path: Path

    @property
    def parts(self) -> dict[str, tuple[str, ...]]:
        return {r: tuple(self.data["parts"]["value"][r]) for r in ROLES}

    @property
    def lens_centre_mm(self) -> np.ndarray:
        return np.array(self.data["lens_centre_body_mm"]["value"], dtype=float)

    @property
    def optical_axis(self) -> np.ndarray:
        a = self.data["optical_axis_body"]["value"]
        return np.array(a) / np.linalg.norm(a)

    @property
    def camera(self) -> dict:
        c = self.data["camera"]
        return {**c["value"], "provenance": c["provenance"], "source": c["source"]}

    @property
    def gel_thickness_m(self) -> float:
        return float(self.data["gel_thickness_m"]["value"])

    @property
    def geometry_source(self) -> str:
        return self.data["geometry_source"]["source"]

    def ref(self) -> dict:
        """What records and episodes store: enough to find the file and to detect it changed."""
        return {"id": self.variant_id, "content_hash": self.content_hash}


def check_part_name(part: str) -> None:
    if not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part):
        raise ValueError("invalid mesh part name")


def _validate(data: dict, path: Path) -> None:
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r} != {SCHEMA}")
    for key in ("geometry_source", "parts", "lens_centre_body_mm", "optical_axis_body", "camera", "gel_thickness_m",
                "finger_probe"):
        if key not in data:
            raise ValueError(f"{path}: missing {key}")
        if "provenance" not in data[key]:
            raise ValueError(f"{path}: {key} has no provenance")
    if set(data["parts"]["value"]) != set(ROLES):
        raise ValueError(f"{path}: parts must map exactly {ROLES}")
    roles = data["parts"]["value"]
    if any(not isinstance(roles[r], list) or not roles[r] for r in ROLES):
        raise ValueError("missing parts for required role")
    parts = [part for r in ROLES for part in roles[r]]
    for part in parts:
        check_part_name(part)
    if len(set(parts)) != len(parts):
        raise ValueError("duplicate part")
    geometry = data.get("geometry", {})
    if geometry.get("kind") != "dome-v1":
        raise ValueError("unsupported geometry")
    from episode_contract import finger_probe as FP

    fp = data["finger_probe"]
    if fp.get("schema") != FP.SCHEMA or fp.get("schema_hash") != FP.SCHEMA_HASH:
        raise ValueError(f"{path}: finger_probe reference does not match {FP.SCHEMA} {FP.SCHEMA_HASH}")


def load_variant(variant_id: str | None = None, directory: Path | None = None) -> FingertipVariant:
    if variant_id is None:
        variant_id = os.environ.get("TRE_FINGERTIP_VARIANT", DEFAULT_VARIANT)
    if not isinstance(variant_id, str) or not re.fullmatch("[A-Za-z0-9_-]+", variant_id):
        raise ValueError("invalid variant name")
    directory = directory if directory is not None else VARIANT_DIR
    if directory is None:
        from copy import deepcopy
        path = Path(profile_path())
        data = deepcopy(param("variant"))
        if data.get("variant_id") != variant_id:
            raise FileNotFoundError(f"no configured variant named {variant_id!r}")
    else:
        path = Path(directory) / f"{variant_id}.json"
        if path.resolve().parent != path.parent.resolve():
            raise ValueError("variant path escapes variant directory")
        data = json.loads(path.read_text(encoding="utf-8"))
    _validate(data, path)
    if data.get("variant_id") != variant_id:
        raise ValueError(f"{path}: variant_id {data.get('variant_id')!r} != file name {variant_id!r}")
    return FingertipVariant(variant_id, data, canonical_hash(data), path)


def active_variant() -> FingertipVariant:
    return load_variant()


def check_variant_ref(ref: dict | None, what: str, directory: Path | None = None) -> None:
    """Reject missing or changed references to a shape profile."""
    if not ref:
        raise ValueError(f"{what} names no fingertip variant")
    if not isinstance(ref, dict) or not isinstance(ref.get("id"), str) or not ref["id"].strip():
        raise ValueError("invalid recorded variant id")
    if not isinstance(ref.get("content_hash"), str):
        raise ValueError("missing recorded variant hash")
    try:
        now = load_variant(ref["id"], directory)
    except FileNotFoundError as exc:
        raise ValueError(f"{what}: fingertip variant {ref['id']!r} not found") from exc
    if now.content_hash != ref["content_hash"]:
        raise ValueError(f"{what}: fingertip variant {ref['id']!r} changed since the record was built "
                         f"({ref['content_hash'][:12]} -> {now.content_hash[:12]})")
