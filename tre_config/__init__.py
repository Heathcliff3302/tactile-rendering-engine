"""Load an explicit, process-local experiment profile. Never search adjacent folders."""
from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

ENV = "TRE_PROFILE"
ROOT = Path(__file__).resolve().parents[1]


class ProfileError(ValueError):
    """An experiment cannot start with the given profile."""


def profile_path() -> Path:
    value = os.environ.get(ENV)
    if not value:
        raise ProfileError("Set TRE_PROFILE to an absolute external JSON file before running the engine.")
    path = Path(value)
    if not path.is_absolute():
        raise ProfileError("TRE_PROFILE must be an absolute path.")
    path = path.resolve()
    if path.is_relative_to(ROOT):
        raise ProfileError("TRE_PROFILE must be outside the source tree.")
    if not path.is_file():
        raise ProfileError("TRE_PROFILE does not point to a readable file.")
    return path


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProfileError("Duplicate key in TRE_PROFILE.")
        result[key] = value
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ProfileError("TRE_PROFILE contains a non-finite number.")
    return number


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_object,
                          parse_float=_finite, parse_constant=_finite)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ProfileError("TRE_PROFILE must contain readable UTF-8 JSON.") from None
    if not isinstance(data, dict):
        raise ProfileError("TRE_PROFILE must contain an object.")
    return data


def _digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=1)
def _snapshot():
    path = profile_path()
    values = _read(path)
    return path, values, _digest(values)


def param(key: str):
    """Read one dotted key. Treat returned arrays and objects as read-only."""
    value = _snapshot()[1]
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ProfileError(f"Missing TRE_PROFILE field {key}")
        value = value[part]
    if value is None:
        raise ProfileError(f"Unset TRE_PROFILE field {key}")
    return value


def profile_digest() -> str:
    """Reject profile edits during a run before sealing or accepting its results."""
    path, _, digest = _snapshot()
    if profile_path() != path or _digest(_read(path)) != digest:
        raise ProfileError("TRE_PROFILE changed during the run. Start a new process.")
    # Test-only expectations do not affect generated data or model selection.
    return _digest({key: value for key, value in _snapshot()[1].items() if key != "tests"})
