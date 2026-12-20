"""Inspect required configuration names or check a local synthetic profile."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tre_config import ProfileError, param, profile_digest


def required_keys(include_tests=False):
    """Inspect literal lookups without importing any configured engine modules."""
    folders = ["world", "contact_field", "episode_contract", "synth", "forward_models",
               "benchmark", "tools", "experiments"]
    if include_tests:
        folders.append("tests")
    keys = set()
    for folder in folders:
        for path in (ROOT / folder).glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args):
                    continue
                key = node.args[0]
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                    continue
                if node.func.id == "param":
                    keys.add(key.value)
                if node.func.id == "_scene_value" and folder == "world":
                    keys.add("geometry.scene." + key.value)
    return sorted(keys)


def validate(keys):
    profile_digest()
    missing = []
    for key in keys:
        try:
            param(key)
        except ProfileError:
            missing.append(key)
    if missing:
        raise ProfileError("Missing or unset profile fields " + ", ".join(missing))

    from episode_contract import contact_b, finger_probe, material_a, tactile_out
    from synth.layer3_gen import press_scenarios, stroke_scenarios
    from synth.library import HELDOUT_MATERIALS, REFERENCE_MATERIAL, synthetic_materials_a
    from world.variant import active_variant

    for contract in (contact_b, finger_probe, material_a, tactile_out):
        if contract.compute_schema_hash() != contract.SCHEMA_HASH:
            raise ProfileError(f"Schema mismatch in {contract.__name__}")
    active_variant()
    materials = synthetic_materials_a()
    names = {item.material_id for item in materials}
    if len(names) != len(materials) or REFERENCE_MATERIAL not in names:
        raise ProfileError("Duplicate material or missing reference material.")
    if not set(HELDOUT_MATERIALS) < names or REFERENCE_MATERIAL in HELDOUT_MATERIALS:
        raise ProfileError("Incompatible material holdout.")
    counts = [len(press_scenarios()), len(stroke_scenarios())]
    if counts != param("matrix.record_counts") or sum(counts) != param("matrix.records"):
        raise ProfileError("Motion inventory disagrees with the declared matrix.")
    if sum(counts) * len(materials) != param("matrix.episodes"):
        raise ProfileError("Episode count disagrees with the declared matrix.")
    profile_digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", action="store_true", help="list lookup names only, without a profile")
    parser.add_argument("--tests", action="store_true", help="include local test fixtures")
    args = parser.parse_args()
    keys = required_keys(args.tests)
    if args.keys:
        print(*keys, sep="\n")
        return
    try:
        validate(keys)
    except (ProfileError, ValueError, KeyError, TypeError, IndexError) as error:
        # Missing fields and invalid inputs must never echo supplied values.
        parser.error(str(error) if isinstance(error, ProfileError) else "Incompatible profile structure.")
    print("Profile keys, contract digests and matrix inventory agree.")


if __name__ == "__main__":
    main()
