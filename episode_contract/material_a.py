"""Encode material properties with explicit units, provenance, availability and applicability."""

from __future__ import annotations

from tre_config import param

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .cards import PROVENANCES, MaterialCard

SCHEMA = "tre-material-a/v1"
V_REF_MPS = param("geometry.material_a.v_ref_mps")                          # damping reference rate (material contract reference scale)
STATUSES = ("given", "unavailable", "not_applicable", "reserved")
STATUS_SEMANTICS = {
    "given": {"vector": "encoded value", "available": True, "applicable": True},
    "unavailable": {"vector": 0.0, "available": False, "applicable": True},
    "not_applicable": {"vector": 0.0, "available": False, "applicable": False},
    "reserved": {"vector": "excluded", "available": None, "applicable": None},
}
RESERVED_PREFIX = "finger_"
#: Sources of the finger x standard-probe constants (finger_probe.py). A material slot
#: whose source_id is one of these is a finger parameter passed off as an object one.
FINGER_SOURCE_IDS = tuple(param("geometry.material_a.finger_source_ids"))

# name, group, unit, encoding, range (lo, hi) or None, n/a rule id
_SLOT_ROWS = (
    ('rigid', 'stiffness', 'bool', {'kind': 'bool'}, None, 'never'),
    ('compliance_pa_inv', 'stiffness', '1/Pa', {"kind": "log10", "scale": param("geometry.material_a.compliance_pa_inv.scale")}, tuple(param("geometry.material_a.compliance_pa_inv.range")), 'rigid_true'),
    ('poisson_ratio', 'stiffness', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.poisson_ratio.range")), 'never'),
    ('damping_gain', 'damping', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.damping_gain.range")), 'never'),
    ('damping_rate_exponent', 'damping', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.damping_rate_exponent.range")), 'damping_gain_zero'),
    ('recovery_time_s', 'recovery', 's', {"kind": "log10", "scale": param("geometry.material_a.recovery_time_s.scale")}, tuple(param("geometry.material_a.recovery_time_s.range")), 'damping_gain_zero'),
    ('relaxation_fraction', 'recovery', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.relaxation_fraction.range")), 'never'),
    ('relaxation_time_s', 'recovery', 's', {"kind": "log10", "scale": param("geometry.material_a.relaxation_time_s.scale")}, tuple(param("geometry.material_a.relaxation_time_s.range")), 'relaxation_fraction_zero'),
    ('friction_static', 'friction', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.friction_static.range")), 'never'),
    ('friction_kinetic', 'slip', '1', {'kind': 'linear'}, tuple(param("geometry.material_a.friction_kinetic.range")), 'never'),
    ('slip_transition_velocity_mps', 'slip', 'm/s', {"kind": "log10", "scale": param("geometry.material_a.slip_transition_velocity_mps.scale")}, tuple(param("geometry.material_a.slip_transition_velocity_mps.range")), 'never'),
    ('roughness_ra_m', 'roughness', 'm', {"kind": "log10", "scale": param("geometry.material_a.roughness_ra_m.scale")}, tuple(param("geometry.material_a.roughness_ra_m.range")), 'never'),
    ('roughness_wavelength_m', 'roughness', 'm', {"kind": "log10", "scale": param("geometry.material_a.roughness_wavelength_m.scale")}, tuple(param("geometry.material_a.roughness_wavelength_m.range")), 'never'),
    ('vibration_reserved', 'vibration', '-', {'kind': 'reserved'}, None, 'reserved'),
)
SLOTS = tuple({"name": n, "group": g, "unit": u, "encoding": e, "range": r, "not_applicable_rule": a}
              for n, g, u, e, r, a in _SLOT_ROWS)
SLOT_NAMES = tuple(s["name"] for s in SLOTS)
VECTOR_SLOTS = tuple(s["name"] for s in SLOTS if s["encoding"]["kind"] != "reserved")
N_VECTOR = len(VECTOR_SLOTS)
NA_RULES = {
    "never": "never not_applicable",
    "rigid_true": "not_applicable iff rigid is given true",
    "damping_gain_zero": "not_applicable iff damping_gain is given 0",
    "relaxation_fraction_zero": "not_applicable iff relaxation_fraction is given 0",
    "reserved": "always reserved",
}
REJECTION_RULES = (
    "given_without_value",
    "unavailable_or_na_with_value",
    "unit_mismatch",
    "out_of_range",
    "reserved_with_value",
    "kinetic_above_static",
    "na_rule_mismatch",
    "finger_reserved_prefix",
    "finger_source_as_literature",
    "unknown_or_missing_slot",
    "bad_provenance",
)


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def schema_spec() -> dict:
    """What SCHEMA_HASH covers."""
    return {"schema": SCHEMA, "slots": [dict(s) for s in SLOTS], "constants": {"V_REF_MPS": V_REF_MPS},
            "statuses": list(STATUSES), "status_semantics": STATUS_SEMANTICS, "na_rules": NA_RULES,
            "rejection_rules": list(REJECTION_RULES)}


def compute_schema_hash(spec: dict | None = None) -> str:
    return hashlib.sha256(_canonical(spec or schema_spec()).encode("ascii")).hexdigest()


SCHEMA_HASH = param("geometry.material_a.schema_hash")


IDENTIFIABILITY_VERSION = "v1"
IDENTIFIABILITY = param("geometry.material_a.identifiability")


@dataclass(frozen=True)
class SlotValue:
    status: str
    value: float | bool | None = None
    provenance: str | None = None
    source_id: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {"status": self.status, "value": self.value, "provenance": self.provenance,
                "source_id": self.source_id, "note": self.note}

    @classmethod
    def from_dict(cls, d: dict) -> "SlotValue":
        return cls(d["status"], d.get("value"), d.get("provenance"), d.get("source_id", ""), d.get("note", ""))


def given(value, provenance: str = "synthetic", note: str = "", source_id: str = "") -> SlotValue:
    return SlotValue("given", value, provenance, source_id, note)


def unavailable(provenance: str | None = None, note: str = "") -> SlotValue:
    return SlotValue("unavailable", None, provenance, "", note)


def not_applicable(note: str = "") -> SlotValue:
    return SlotValue("not_applicable", None, None, "", note)


RESERVED = SlotValue("reserved")


def _encode(slot: dict, value) -> float:
    e = slot["encoding"]
    if e["kind"] == "bool":
        return 1.0 if value else 0.0
    if e["kind"] == "linear":
        return float(value)
    if e["kind"] == "log10":
        return float(math.log10(value / e["scale"]))
    raise ValueError(f"{slot['name']}: encoding {e} has no vector value")


@dataclass(frozen=True)
class MaterialA:
    material_id: str
    name: str
    slots: dict = field(default_factory=dict)       # slot name -> SlotValue
    notes: str = ""

    def __post_init__(self):
        validate(self)

    def get(self, name: str):
        s = self.slots[name]
        return s.value if s.status == "given" else None

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vector, available, applicable), each (13,), in SLOTS order without the reserved slot."""
        vec, avail, appl = np.zeros(N_VECTOR), np.zeros(N_VECTOR, bool), np.zeros(N_VECTOR, bool)
        by_name = {s["name"]: s for s in SLOTS}
        for i, name in enumerate(VECTOR_SLOTS):
            sv = self.slots[name]
            if sv.status == "given":
                vec[i], avail[i], appl[i] = _encode(by_name[name], sv.value), True, True
            else:
                appl[i] = sv.status == "unavailable"
        return vec, avail, appl

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "schema_hash": SCHEMA_HASH, "material_id": self.material_id, "name": self.name,
                "notes": self.notes, "slots": {n: self.slots[n].to_dict() for n in SLOT_NAMES}}

    @classmethod
    def from_dict(cls, d: dict) -> "MaterialA":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unsupported schema {d.get('schema')!r}, expected {SCHEMA!r}")
        if d.get("schema_hash") != SCHEMA_HASH:
            raise ValueError("material A schema hash differs from the frozen contract")
        return cls(d["material_id"], d["name"], {n: SlotValue.from_dict(v) for n, v in d["slots"].items()},
                   d.get("notes", ""))


def _na_expected(rule: str, slots: dict) -> bool | None:
    """Whether the slot must be not_applicable.

    * ``rigid_true``: True / False from a given ``rigid``; None if ``rigid`` is not given (the
      rule cannot decide, so n/a is then refused by the caller).
    * ``damping_gain_zero`` / ``relaxation_fraction_zero``: True only if the controlling slot is
      given and 0; False otherwise, including when it is not given (an unknown beta cannot make
      alpha meaningless).
    * ``never``: False.
    """
    if rule == "never":
        return False
    if rule == "rigid_true":
        s = slots["rigid"]
        return bool(s.value) if s.status == "given" else None
    if rule in ("damping_gain_zero", "relaxation_fraction_zero"):
        s = slots["damping_gain" if rule == "damping_gain_zero" else "relaxation_fraction"]
        return (s.value == 0) if s.status == "given" else False
    return None


def validate(m: MaterialA) -> None:
    """Load-time rejection. Raises ValueError naming the rule."""
    def reject(rule, msg):
        raise ValueError(f"[{rule}] {m.material_id}: {msg}")

    if m.material_id.startswith(RESERVED_PREFIX):
        reject("finger_reserved_prefix", f"material_id must not start with {RESERVED_PREFIX!r}")
    if set(m.slots) != set(SLOT_NAMES):
        reject("unknown_or_missing_slot", f"slots {sorted(set(m.slots) ^ set(SLOT_NAMES))}")
    for slot in SLOTS:
        name, sv = slot["name"], m.slots[slot["name"]]
        if sv.status not in STATUSES:
            reject("unknown_or_missing_slot", f"{name}: status {sv.status!r}")
        if slot["encoding"]["kind"] == "reserved":
            if sv.status != "reserved" or sv.value is not None:
                reject("reserved_with_value", f"{name} must be reserved with no value")
            continue
        if sv.status == "reserved":
            reject("unknown_or_missing_slot", f"{name} cannot be reserved")
        if sv.status == "given":
            if sv.value is None:
                reject("given_without_value", name)
            if sv.provenance not in PROVENANCES:
                reject("bad_provenance", f"{name}: {sv.provenance!r}")
            if sv.provenance == "literature" and sv.source_id in FINGER_SOURCE_IDS:
                reject("finger_source_as_literature", f"{name} comes from the finger x probe constants")
            if slot["unit"] == "bool":
                if not isinstance(sv.value, bool):
                    reject("unit_mismatch", f"{name} must be a bool")
            else:
                if isinstance(sv.value, bool) or not isinstance(sv.value, (int, float)) or not math.isfinite(sv.value):
                    reject("unit_mismatch", f"{name} must be a finite number in {slot['unit']}")
                lo, hi = slot["range"]
                hi = m.slots[hi].value if isinstance(hi, str) else hi
                if hi is None:
                    hi = param("geometry.material_a.friction_static.range")[1]
                if not lo <= sv.value <= hi:
                    reject("out_of_range", f"{name}={sv.value} outside [{lo}, {hi}]")
        elif sv.value is not None:
            reject("unavailable_or_na_with_value", f"{name} is {sv.status} but has a value")
        elif sv.provenance is not None and sv.provenance not in PROVENANCES:
            reject("bad_provenance", f"{name}: {sv.provenance!r}")
    for slot in SLOTS:
        rule = slot["not_applicable_rule"]
        if rule == "reserved":
            continue
        expect = _na_expected(rule, m.slots)
        is_na = m.slots[slot["name"]].status == "not_applicable"
        if expect is not None and expect != is_na:
            reject("na_rule_mismatch", f"{slot['name']}: {NA_RULES[rule]}, but status is "
                                       f"{m.slots[slot['name']].status}")
        if expect is None and is_na:
            reject("na_rule_mismatch", f"{slot['name']}: n/a cannot be decided ({NA_RULES[rule]})")
    # Defensive declaration only: mu_k > mu_s is in practice refused by ``out_of_range`` above,


    # lists it and it is part of the hashed REJECTION_RULES.
    mus, muk = m.get("friction_static"), m.get("friction_kinetic")
    if mus is not None and muk is not None and muk > mus:
        reject("kinetic_above_static", f"friction_kinetic {muk} > friction_static {mus}")


def from_material_card(card: MaterialCard) -> MaterialA:
    """v1 MaterialCard -> A. E, nu -> compliance; rigid, mu_s, mu_k, Ra copied;
    every other slot unavailable (damping is never filled in as 0); provenance copied."""
    def param(p, unit_note=""):
        return given(p.value, p.provenance, p.note) if p.value is not None else unavailable(p.provenance, p.note)

    nu = card.poisson_ratio
    slots = {n: unavailable(note="not in the v1 MaterialCard") for n in SLOT_NAMES}
    slots["vibration_reserved"] = RESERVED
    slots["rigid"] = given(bool(card.rigid), card.youngs_modulus_pa.provenance)
    if card.rigid:
        slots["compliance_pa_inv"] = not_applicable("rigid")
    else:
        slots["compliance_pa_inv"] = given((1.0 - nu.value ** 2) / card.youngs_modulus_pa.value,
                                           card.youngs_modulus_pa.provenance, "(1 - nu^2) / E from the MaterialCard")
    slots["poisson_ratio"] = param(nu)
    slots["friction_static"] = param(card.friction_static)
    slots["friction_kinetic"] = param(card.friction_kinetic)
    slots["roughness_ra_m"] = param(card.roughness_ra_m)
    return MaterialA(card.material_id, card.name, slots, card.notes)
