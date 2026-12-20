"""Layer 1 input cards: what the touched object and the fingertip are.

Materials are described by physical parameters,
not learned embeddings, so the engine stays editable and explainable. Every
number carries its provenance so an assumed or synthetic value can never pass
for a measured one.

Friction is a pair property. ``friction_*`` on a material card always means
"this material against the fingertip gel of the recording sensor".
"""

from __future__ import annotations

from tre_config import param

import math
from dataclasses import asdict, dataclass

PROVENANCES = ("measured", "datasheet", "literature", "assumed", "synthetic")
PROBE_KINDS = ("sphere", "plane")


@dataclass(frozen=True)
class Param:
    """One physical value with unit and provenance. ``value=None`` means unknown."""

    value: float | None
    unit: str
    provenance: str
    note: str = ""

    def __post_init__(self):
        if self.provenance not in PROVENANCES:
            raise ValueError(f"provenance {self.provenance!r} not in {PROVENANCES}")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError(f"non-finite value {self.value!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Param":
        return cls(**data)


def _check_unit(name: str, param: Param, unit: str) -> None:
    if param.unit != unit:
        raise ValueError(f"{name} must be in {unit!r}, got {param.unit!r}")


def _range(name: str, param: Param, lo: float, hi: float, *, required: bool) -> None:
    if param.value is None:
        if required:
            raise ValueError(f"{name} is required")
        return
    if not lo <= param.value <= hi:
        raise ValueError(f"{name}={param.value} outside [{lo}, {hi}]")


def elastic_compliance(youngs: Param, poisson: Param) -> float:
    """(1 - nu^2) / E, the Hertz compliance of one body. Zero for a rigid body."""
    if youngs.value is None:
        return 0.0
    return (1.0 - poisson.value**2) / youngs.value


def shear_compliance(youngs: Param, poisson: Param) -> float:
    """(2 - nu) / G, the Mindlin tangential compliance of one body. Zero if rigid."""
    if youngs.value is None:
        return 0.0
    shear_modulus = youngs.value / (2.0 * (1.0 + poisson.value))
    return (2.0 - poisson.value) / shear_modulus


@dataclass(frozen=True)
class MaterialCard:
    """The touched object's material. Geometry lives in ``ProbeGeometry``."""

    material_id: str
    name: str
    category: str
    rigid: bool
    youngs_modulus_pa: Param
    poisson_ratio: Param
    friction_static: Param
    friction_kinetic: Param
    roughness_ra_m: Param
    notes: str = ""

    def __post_init__(self):
        _check_unit("youngs_modulus_pa", self.youngs_modulus_pa, "Pa")
        _check_unit("poisson_ratio", self.poisson_ratio, "1")
        _check_unit("friction_static", self.friction_static, "1")
        _check_unit("friction_kinetic", self.friction_kinetic, "1")
        _check_unit("roughness_ra_m", self.roughness_ra_m, "m")
        if self.rigid and self.youngs_modulus_pa.value is not None:
            raise ValueError("a rigid material must leave youngs_modulus_pa unknown (None)")
        if not self.rigid:
            _range("youngs_modulus_pa", self.youngs_modulus_pa, *param("geometry.cards.youngs_modulus_pa"), required=True)
        _range("poisson_ratio", self.poisson_ratio, *param("geometry.cards.poisson_ratio"), required=True)
        _range("friction_static", self.friction_static, *param("geometry.cards.friction_static"), required=True)
        _range("friction_kinetic", self.friction_kinetic, *param("geometry.cards.friction_kinetic"), required=True)
        _range("roughness_ra_m", self.roughness_ra_m, *param("geometry.cards.roughness_ra_m"), required=False)
        if self.friction_kinetic.value > self.friction_static.value:
            raise ValueError("friction_kinetic must not exceed friction_static")

    @property
    def compliance(self) -> float:
        return elastic_compliance(self.youngs_modulus_pa, self.poisson_ratio)

    @property
    def tangential_compliance(self) -> float:
        return shear_compliance(self.youngs_modulus_pa, self.poisson_ratio)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MaterialCard":
        kwargs = dict(data)
        for key in ("youngs_modulus_pa", "poisson_ratio", "friction_static",
                    "friction_kinetic", "roughness_ra_m"):
            kwargs[key] = Param.from_dict(data[key])
        return cls(**kwargs)


@dataclass(frozen=True)
class SensorCard:
    """The fingertip: gel mechanics, tip curvature and the marker / depth layout.

    Coordinates are in the gel-surface frame: origin at the gel centre, x and y
    on the surface, z positive into the gel. Lengths in metres.
    """

    sensor_id: str
    gel_youngs_modulus_pa: Param
    gel_poisson_ratio: Param
    gel_thickness_m: Param
    tip_radius_m: Param
    marker_ref_m: tuple[tuple[float, float], ...]
    depth_shape: tuple[int, int] | None
    depth_pitch_m: float | None
    frame_rate_hz: float
    force_rate_hz: float
    notes: str = ""

    def __post_init__(self):
        _check_unit("gel_youngs_modulus_pa", self.gel_youngs_modulus_pa, "Pa")
        _check_unit("gel_poisson_ratio", self.gel_poisson_ratio, "1")
        _check_unit("gel_thickness_m", self.gel_thickness_m, "m")
        _check_unit("tip_radius_m", self.tip_radius_m, "m")
        _range("gel_youngs_modulus_pa", self.gel_youngs_modulus_pa, *param("geometry.cards.gel_youngs_modulus_pa"), required=False)
        _range("gel_poisson_ratio", self.gel_poisson_ratio, *param("geometry.cards.gel_poisson_ratio"), required=True)
        _range("gel_thickness_m", self.gel_thickness_m, *param("geometry.cards.gel_thickness_m"), required=False)
        _range("tip_radius_m", self.tip_radius_m, *param("geometry.cards.tip_radius_m"), required=False)
        if len(self.marker_ref_m) == 0:
            raise ValueError("marker-led design: a sensor card needs a marker layout")
        if (self.depth_shape is None) != (self.depth_pitch_m is None):
            raise ValueError("depth_shape and depth_pitch_m must be given together")

    @property
    def n_markers(self) -> int:
        return len(self.marker_ref_m)

    def depth_grid_m(self):
        """(H, W, 2) xy coordinates of depth pixels, centred on the gel origin."""
        import numpy as np

        if self.depth_shape is None:
            return None
        rows, cols = self.depth_shape
        ys = (np.arange(rows) - (rows - 1) / 2.0) * self.depth_pitch_m
        xs = (np.arange(cols) - (cols - 1) / 2.0) * self.depth_pitch_m
        gx, gy = np.meshgrid(xs, ys)
        return np.stack([gx, gy], axis=-1)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["marker_ref_m"] = [list(p) for p in self.marker_ref_m]
        out["depth_shape"] = list(self.depth_shape) if self.depth_shape else None
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "SensorCard":
        kwargs = dict(data)
        for key in ("gel_youngs_modulus_pa", "gel_poisson_ratio", "gel_thickness_m", "tip_radius_m"):
            kwargs[key] = Param.from_dict(data[key])
        kwargs["marker_ref_m"] = tuple(tuple(p) for p in data["marker_ref_m"])
        kwargs["depth_shape"] = tuple(data["depth_shape"]) if data["depth_shape"] else None
        return cls(**kwargs)


@dataclass(frozen=True)
class ProbeGeometry:
    """Shape of the touched object near the contact. ``plane`` = a flat surface (a table)."""

    kind: str
    radius_m: float | None = None

    def __post_init__(self):
        if self.kind not in PROBE_KINDS:
            raise ValueError(f"probe kind {self.kind!r} not in {PROBE_KINDS}")
        if self.kind == "sphere" and not (self.radius_m and self.radius_m > 0):
            raise ValueError("a sphere probe needs a positive radius_m")
        if self.kind == "plane" and self.radius_m is not None:
            raise ValueError("a plane has no radius")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ProbeGeometry":
        return cls(**data)
