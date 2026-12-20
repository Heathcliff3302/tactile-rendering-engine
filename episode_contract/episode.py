"""One recorded (or synthesised) touch: inputs, observed outputs, provenance.

An episode is split by construction into what a forward model may see
(``Query``: layer 1 = material + geometry + fingertip action) and what it must
predict (gel deformation and force). ``Episode.query()`` strips the outputs, so
a model under evaluation cannot read the answer.

Conventions (gel-surface frame of the sensor card):

* ``probe_pos_m[:, :2]`` is the contact centre on the gel surface.
* ``probe_pos_m[:, 2]`` is the approach: 0 at first contact, positive into the gel.
* ``force_n`` is the force the object exerts on the gel (Fx, Fy, Fz), z into the gel.
* ``marker_disp_m`` is the in-plane displacement of each marker from its
  reference position.
* ``depth_m`` is the optional, auxiliary surface depth map (z into the gel).

On disk: ``<dir>/episode.json`` (metadata) + ``<dir>/arrays.npz``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cards import MaterialCard, ProbeGeometry, SensorCard

SCHEMA_V1 = "tre-episode/v1"


SCHEMA = "tre-episode/v2"
SOURCES = ("synthetic", "external_recording")
ACTION_TYPES = ("press", "stroke")


@dataclass(frozen=True)
class Query:
    """Everything a forward model is allowed to see."""

    episode_id: str
    action_type: str
    material: MaterialCard
    sensor: SensorCard
    probe: ProbeGeometry
    t_s: np.ndarray
    probe_pos_m: np.ndarray

    @property
    def marker_ref_m(self) -> np.ndarray:
        return np.asarray(self.sensor.marker_ref_m, dtype=np.float64)

    @property
    def n_frames(self) -> int:
        return int(self.t_s.shape[0])


@dataclass
class Episode:
    episode_id: str
    source: str
    generator: str
    action_type: str
    material: MaterialCard
    sensor: SensorCard
    probe: ProbeGeometry
    t_s: np.ndarray
    probe_pos_m: np.ndarray
    marker_disp_m: np.ndarray
    marker_valid: np.ndarray
    force_n: np.ndarray
    depth_m: np.ndarray | None = None
    tags: dict = field(default_factory=dict)

    def __post_init__(self):
        self.validate()

    @property
    def n_frames(self) -> int:
        return int(self.t_s.shape[0])

    @property
    def synthetic(self) -> bool:
        return self.source == "synthetic"

    def validate(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source {self.source!r} not in {SOURCES}")
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"action_type {self.action_type!r} not in {ACTION_TYPES}")
        n_frames, n_markers = self.n_frames, self.sensor.n_markers
        expected = {
            "t_s": (n_frames,),
            "probe_pos_m": (n_frames, 3),
            "marker_disp_m": (n_frames, n_markers, 2),
            "marker_valid": (n_frames, n_markers),
            "force_n": (n_frames, 3),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}")
        if self.marker_valid.dtype != np.bool_:
            raise ValueError("marker_valid must be boolean")
        if n_frames > 1 and not np.all(np.diff(self.t_s) > 0):
            raise ValueError("t_s must be strictly increasing (one shared clock)")
        if self.depth_m is not None:
            if self.sensor.depth_shape is None:
                raise ValueError("depth_m given but the sensor card declares no depth grid")
            if self.depth_m.shape != (n_frames, *self.sensor.depth_shape):
                raise ValueError(f"depth_m has shape {self.depth_m.shape}")
        for name in ("probe_pos_m", "force_n"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} contains non-finite values")

    def query(self) -> Query:
        return Query(
            episode_id=self.episode_id,
            action_type=self.action_type,
            material=self.material,
            sensor=self.sensor,
            probe=self.probe,
            t_s=self.t_s.copy(),
            probe_pos_m=self.probe_pos_m.copy(),
        )

    def metadata(self) -> dict:
        return {
            "schema": SCHEMA_V1,
            "episode_id": self.episode_id,
            "source": self.source,
            "generator": self.generator,
            "action_type": self.action_type,
            "material": self.material.to_dict(),
            "sensor": self.sensor.to_dict(),
            "probe": self.probe.to_dict(),
            "n_frames": self.n_frames,
            "has_depth": self.depth_m is not None,
            "tags": self.tags,
        }

    def save(self, directory: str | Path) -> Path:
        """Store a legacy episode."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "episode.json").write_text(
            json.dumps(self.metadata(), ensure_ascii=False, indent=2), encoding="utf-8")
        arrays = {
            "t_s": self.t_s,
            "probe_pos_m": self.probe_pos_m,
            "marker_disp_m": self.marker_disp_m,
            "marker_valid": self.marker_valid,
            "force_n": self.force_n,
        }
        if self.depth_m is not None:
            arrays["depth_m"] = self.depth_m
        np.savez_compressed(directory / "arrays.npz", **arrays)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "Episode":
        directory = Path(directory)
        meta = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
        if meta.get("schema") != SCHEMA_V1:
            raise ValueError(f"unsupported schema {meta.get('schema')!r}")
        with np.load(directory / "arrays.npz") as arrays:
            data = {key: arrays[key] for key in arrays.files}
        return cls(
            episode_id=meta["episode_id"],
            source=meta["source"],
            generator=meta["generator"],
            action_type=meta["action_type"],
            material=MaterialCard.from_dict(meta["material"]),
            sensor=SensorCard.from_dict(meta["sensor"]),
            probe=ProbeGeometry.from_dict(meta["probe"]),
            t_s=data["t_s"],
            probe_pos_m=data["probe_pos_m"],
            marker_disp_m=data["marker_disp_m"],
            marker_valid=data["marker_valid"],
            force_n=data["force_n"],
            depth_m=data.get("depth_m"),
            tags=meta["tags"],
        )


#


# wall-clock timing excluded). Loading re-checks the record: content hash, B rebuilt from the

#
# ``field_ref["record_dir"]`` is always a RELATIVE path: on disk relative to the


import os

PHASE3_ROOT = Path(__file__).resolve().parents[1]


def _relative(target: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError as exc:                                    # e.g. different drive on Windows
        raise ValueError(f"layer 2 record {target} cannot be referenced relative to {base}") from exc


def resolve_record_dir(record_dir: str, episode_dir: Path | None) -> Path:
    if Path(record_dir).is_absolute():
        raise ValueError("field_ref.record_dir must be a relative path")
    for base in ([episode_dir] if episode_dir is not None else []) + [PHASE3_ROOT]:
        cand = (base / record_dir).resolve()
        if (cand / "contact_field.json").exists():
            return cand
    raise FileNotFoundError(f"layer 2 record {record_dir!r} found neither next to the episode nor under "
                            f"{PHASE3_ROOT}")

def _contract_hashes() -> dict:
    from . import contact_b, finger_probe, material_a, tactile_out

    return {"material_a": material_a.SCHEMA_HASH, "contact_b": contact_b.SCHEMA_HASH,
            "tactile_out": tactile_out.SCHEMA_HASH, "finger_probe": finger_probe.SCHEMA_HASH}


def _finger_probe_ref() -> dict:
    from . import finger_probe

    return {"schema": finger_probe.SCHEMA, "schema_hash": finger_probe.SCHEMA_HASH}


@dataclass(frozen=True)
class QueryV2:
    """Everything a layer 3 model may see (no tactile output)."""

    episode_id: str
    action_type: str
    a: "object"                            # MaterialA
    b: np.ndarray
    b_available: np.ndarray
    field_ref: dict                        # {"record_dir", "content_hash", "fingertip_variant": {"id", "content_hash"}}
    t_s: np.ndarray                        # (T,)
    pose_body: np.ndarray
    finger_probe: dict                     # {"schema", "schema_hash"} of the finger x probe constants
    sensor: dict                           # {"sensor_id", "camera", "n_markers", "marker_layout"}

    @property
    def n_frames(self) -> int:
        return int(self.t_s.shape[0])


_V2_ARRAYS = ("t_s", "pose_body", "b", "b_available", "contact_point_body_m", "probe_pos_m")
_OUT_ARRAYS = ("force_body_n", "force_contact_n", "marker_disp_px", "marker_valid", "marker_disp_surface_m")


@dataclass
class EpisodeV2:
    episode_id: str
    source: str
    generator: str
    action_type: str
    a: "object"                            # MaterialA
    t_s: np.ndarray
    pose_body: np.ndarray
    b: np.ndarray
    b_available: np.ndarray
    field_ref: dict
    contact_point_body_m: np.ndarray
    probe_pos_m: np.ndarray
    out: "object"                          # TactileOut
    sensor: dict
    finger_probe: dict = field(default_factory=_finger_probe_ref)
    tags: dict = field(default_factory=dict)
    record_path: Path | None = field(default=None, compare=False)   # resolved record dir, not stored

    def __post_init__(self):
        self.validate()

    @property
    def n_frames(self) -> int:
        return int(self.t_s.shape[0])

    @property
    def synthetic(self) -> bool:
        return self.source == "synthetic"

    def validate(self) -> None:
        from . import contact_b, finger_probe
        from .material_a import MaterialA
        from .tactile_out import TactileOut

        if self.source not in SOURCES:
            raise ValueError(f"source {self.source!r} not in {SOURCES}")
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"action_type {self.action_type!r} not in {ACTION_TYPES}")
        if not isinstance(self.a, MaterialA):
            raise ValueError("a must be a MaterialA (contract A)")
        if not isinstance(self.out, TactileOut):
            raise ValueError("out must be a TactileOut (output contract)")
        T = self.n_frames
        shapes = {"t_s": (T,), "pose_body": (T, 7), "b": (T, contact_b.N_COLUMNS),
                  "b_available": (T, contact_b.N_COLUMNS), "contact_point_body_m": (T, 3), "probe_pos_m": (T, 3)}
        for name, shape in shapes.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} has shape {np.asarray(getattr(self, name)).shape}, expected {shape} "
                                 f"(frames must equal t_s)")
        if np.asarray(self.b_available).dtype != np.bool_:
            raise ValueError("b_available must be boolean")
        if T > 1 and not np.all(np.diff(self.t_s) > 0):
            raise ValueError("t_s must be strictly increasing")
        if not np.array_equal(self.out.t_s, self.t_s):
            raise ValueError("the tactile output is not on the episode clock")
        for key in ("record_dir", "content_hash"):
            if not self.field_ref.get(key):
                raise ValueError(f"field_ref lacks {key}")
        if Path(self.field_ref["record_dir"]).is_absolute():
            raise ValueError("field_ref.record_dir must be a relative path")
        if self.finger_probe != {"schema": finger_probe.SCHEMA, "schema_hash": finger_probe.SCHEMA_HASH}:
            raise ValueError("finger_probe reference differs from the frozen constants")

    def query(self) -> QueryV2:
        ref = dict(self.field_ref)
        if self.record_path is not None:
            ref["record_dir_resolved"] = Path(self.record_path).as_posix()
        return QueryV2(self.episode_id, self.action_type, self.a, self.b.copy(), self.b_available.copy(),
                       ref, self.t_s.copy(), self.pose_body.copy(), dict(self.finger_probe), dict(self.sensor))

    def metadata(self) -> dict:
        return {"schema": SCHEMA, "contracts": _contract_hashes(), "episode_id": self.episode_id,
                "source": self.source, "generator": self.generator, "action_type": self.action_type,
                "a": self.a.to_dict(), "field_ref": self.field_ref, "sensor": self.sensor,
                "finger_probe": self.finger_probe, "n_frames": self.n_frames,
                "frame": "fingertip body frame; probe_pos_m is backward compatibility only",
                "tags": self.tags}

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = self.metadata()
        if self.record_path is None:
            raise ValueError("record_path unresolved: build the episode from a record or load it first")
        meta["field_ref"] = dict(self.field_ref, record_dir=_relative(Path(self.record_path), directory.resolve()))
        (directory / "episode.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        arrays = {k: getattr(self, k) for k in _V2_ARRAYS}
        arrays.update({f"out_{k}": getattr(self.out, k) for k in _OUT_ARRAYS})
        np.savez_compressed(directory / "arrays.npz", **arrays)
        return directory

    @classmethod
    def load(cls, directory: str | Path, *, verify_record: bool = True) -> "EpisodeV2":
        from .material_a import MaterialA
        from .tactile_out import TactileOut

        directory = Path(directory)
        meta = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"unsupported schema {meta.get('schema')!r}, expected {SCHEMA!r}")
        needed = ("contracts", "a", "field_ref", "sensor", "finger_probe", "episode_id", "source", "generator",
                  "action_type")
        missing = [k for k in needed if k not in meta]
        if missing:
            raise ValueError(f"not a v2 episode: episode.json lacks {missing}")
        if meta["contracts"] != _contract_hashes():
            raise ValueError("episode was written against different contract hashes")
        with np.load(directory / "arrays.npz") as z:
            names = list(_V2_ARRAYS) + [f"out_{k}" for k in _OUT_ARRAYS]
            lacking = [k for k in names if k not in z.files]
            if lacking:
                raise ValueError(f"not a v2 episode: arrays.npz lacks {lacking}")
            data = {k: z[k] for k in names}
        out = TactileOut(data["t_s"], *(data[f"out_{k}"] for k in _OUT_ARRAYS))
        ep = cls(meta["episode_id"], meta["source"], meta["generator"], meta["action_type"],
                 MaterialA.from_dict(meta["a"]), data["t_s"], data["pose_body"], data["b"], data["b_available"],
                 meta["field_ref"], data["contact_point_body_m"], data["probe_pos_m"], out, meta["sensor"],
                 meta["finger_probe"], meta.get("tags", {}),
                 resolve_record_dir(meta["field_ref"]["record_dir"], directory.resolve()))
        from world.variant import check_variant_ref

        check_variant_ref(meta["field_ref"].get("fingertip_variant"), f"episode {meta['episode_id']}")
        if verify_record:
            verify_field_ref(ep)
        return ep


def _record_views(record_dir: str | Path):
    """(frame table, world arrays, field record) of a layer 2 record, loaded with its own checks."""
    from contact_field.replay import load_record, load_world

    record = load_record(record_dir)
    if record.tables is None:
        raise ValueError(f"{record_dir}: layer 3 needs a contact_field v2 record (frame table)")
    return record.tables["frames"], load_world(record_dir), record


def verify_field_ref(ep: "EpisodeV2") -> None:
    """Verify the geometry and content referenced by this episode."""
    from . import contact_b
    from .frames import contact_point_body, pose_body, record_content_hash

    d = Path(ep.record_path) if ep.record_path is not None else resolve_record_dir(ep.field_ref["record_dir"], None)
    h = record_content_hash(d)
    if h != ep.field_ref["content_hash"]:
        raise ValueError(f"field_ref content hash mismatch: the layer 2 record {d} changed")
    frames, world, record = _record_views(d)
    if record.metadata.get("fingertip_variant") != ep.field_ref.get("fingertip_variant"):
        raise ValueError(f"field_ref fingertip variant {ep.field_ref.get('fingertip_variant')} != the layer 2 "
                         f"record's {record.metadata.get('fingertip_variant')}")
    b, avail = contact_b.from_frame_table(frames)
    checks = {"t_s": np.array_equal(world["t_s"], ep.t_s),
              "pose_body": np.array_equal(pose_body(world), ep.pose_body),
              "b": np.array_equal(b, ep.b) and np.array_equal(avail, ep.b_available),
              "contact_point_body_m": np.array_equal(contact_point_body(frames), ep.contact_point_body_m,
                                                     equal_nan=True)}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"episode differs from its layer 2 record in {bad}")


def episode_v2_from_record(record_dir: str | Path, a, *, episode_id: str, action_type: str, out,
                           source: str = "synthetic", generator: str = "", tags: dict | None = None) -> EpisodeV2:
    """Build a v2 episode on the clock of a layer 1 + layer 2 record (its frames are the episode's)."""
    from . import contact_b
    from .frames import contact_point_body, pose_body, probe_pos_compat, record_content_hash

    from .markers import N_MARKERS, marker_layout

    record_dir = Path(record_dir).resolve()
    frames, world, record = _record_views(record_dir)
    b, avail = contact_b.from_frame_table(frames)
    pose = pose_body(world)
    sensor = {"sensor_id": record.metadata["fingertip_variant"]["id"], "camera": record.metadata["grid"]["camera"],
              "n_markers": N_MARKERS, "marker_layout": marker_layout(record.grid).ref()}
    return EpisodeV2(episode_id, source, generator, action_type, a, np.asarray(world["t_s"], float), pose, b, avail,
                     {"record_dir": _relative(record_dir, PHASE3_ROOT), "content_hash": record_content_hash(record_dir),
                      "fingertip_variant": record.metadata.get("fingertip_variant")},
                     contact_point_body(frames), probe_pos_compat(frames, pose), out, sensor,
                     tags=dict(tags or {}), record_path=record_dir)
