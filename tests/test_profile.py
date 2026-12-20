"""Configuration boundary tests that run without an experiment profile."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import pytest

import tre_config as config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    # Give each test its own snapshot without mutating the process-wide engine state.
    monkeypatch.setattr(config, "ROOT", tmp_path / "source")
    monkeypatch.setattr(config, "_snapshot", lru_cache(maxsize=1)(config._snapshot.__wrapped__))
    target = tmp_path / "external.json"
    monkeypatch.setenv(config.ENV, str(target))
    return target


def test_requires_explicit_absolute_path(isolated, monkeypatch):
    monkeypatch.delenv(config.ENV)
    with pytest.raises(config.ProfileError, match="Set TRE_PROFILE"):
        config.profile_path()
    monkeypatch.setenv(config.ENV, "relative.json")
    with pytest.raises(config.ProfileError, match="absolute"):
        config.profile_path()


def test_rejects_profile_inside_source(isolated, monkeypatch):
    config.ROOT.mkdir()
    target = config.ROOT / "profile.json"
    target.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(config.ENV, str(target))
    with pytest.raises(config.ProfileError, match="outside"):
        config.profile_path()


@pytest.mark.parametrize("text", ["[]", "{", '{"key":true,"key":false}', '{"key":NaN}'])
def test_invalid_profiles_fail_closed(isolated, text):
    isolated.write_text(text, encoding="utf-8")
    with pytest.raises(config.ProfileError):
        config.profile_digest()


def test_missing_fields_and_profile_changes(isolated):
    isolated.write_text(json.dumps({"sample": {"flag": False, "empty": None}}), encoding="utf-8")
    assert config.param("sample.flag") is False
    with pytest.raises(config.ProfileError, match="sample.missing"):
        config.param("sample.missing")
    with pytest.raises(config.ProfileError, match="sample.empty"):
        config.param("sample.empty")
    config.profile_digest()
    isolated.write_text("{}", encoding="utf-8")
    with pytest.raises(config.ProfileError, match="changed"):
        config.profile_digest()


def test_source_can_be_inspected_without_a_profile(monkeypatch):
    monkeypatch.delenv(config.ENV, raising=False)
    cmd = [sys.executable, "tools/check_profile.py", "--tests"]
    keys = subprocess.run(cmd + ["--keys"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert {"variant", "materials.response", "tests.a0_variant"} <= set(keys.stdout.splitlines())
    missing = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert missing.returncode and "Set TRE_PROFILE" in missing.stderr
