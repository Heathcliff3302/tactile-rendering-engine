import numpy as np
import pytest

from episode_contract import Episode, MaterialCard, Param, ProbeGeometry
from synth import make_dataset, synthetic_materials, synthetic_sensor
from tre_config import param

CASE = param("tests.contract")


def _card(**overrides):
    base = dict(
        material_id="m", name="m", category="elastomer", rigid=False,
        youngs_modulus_pa=Param(CASE["youngs_modulus_pa"], "Pa", "synthetic"),
        poisson_ratio=Param(CASE["poisson_ratio"], "1", "synthetic"),
        friction_static=Param(CASE["static"], "1", "synthetic"),
        friction_kinetic=Param(CASE["kinetic"], "1", "synthetic"),
        roughness_ra_m=Param(None, "m", "assumed"),
    )
    base.update(overrides)
    return MaterialCard(**base)


def test_material_card_round_trip():
    for card in synthetic_materials():
        assert MaterialCard.from_dict(card.to_dict()) == card


def test_sensor_card_round_trip():
    sensor = synthetic_sensor()
    assert type(sensor).from_dict(sensor.to_dict()) == sensor


@pytest.mark.parametrize("overrides", [
    {"youngs_modulus_pa": Param(CASE["youngs_modulus_pa"], "MPa", "synthetic")},            # wrong unit
    {"rigid": True},                                                  # rigid with a modulus
    {"youngs_modulus_pa": Param(None, "Pa", "synthetic")},             # soft with no modulus
    {"friction_kinetic": Param(CASE["high_kinetic"], "1", "synthetic")},                # kinetic > static
    {"poisson_ratio": Param(CASE["invalid_poisson"], "1", "synthetic")},                   # out of range
])
def test_material_card_rejects(overrides):
    with pytest.raises(ValueError):
        _card(**overrides)


def test_provenance_is_closed():
    with pytest.raises(ValueError):
        Param(CASE["sample_value"], "1", "typical")


def test_plane_has_no_radius():
    with pytest.raises(ValueError):
        ProbeGeometry("plane", CASE["probe_size_m"])


def test_episode_save_load_round_trip(tmp_path):
    episode = make_dataset(presses_per_material=1, strokes_per_material=1,
                           materials=synthetic_materials()[:1])[1]
    loaded = Episode.load(episode.save(tmp_path / "ep"))
    assert loaded.metadata() == episode.metadata()
    for name in ("t_s", "probe_pos_m", "marker_disp_m", "marker_valid", "force_n", "depth_m"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(episode, name))


def test_episode_rejects_shape_and_clock_errors():
    episode = make_dataset(presses_per_material=1, strokes_per_material=0,
                           materials=synthetic_materials()[:1])[0]
    with pytest.raises(ValueError):
        episode.force_n = episode.force_n[:, :2]
        episode.validate()
    episode = make_dataset(presses_per_material=1, strokes_per_material=0,
                           materials=synthetic_materials()[:1])[0]
    with pytest.raises(ValueError):
        episode.t_s = episode.t_s[::-1].copy()
        episode.validate()


def test_query_carries_no_outputs():
    episode = make_dataset(presses_per_material=1, strokes_per_material=0,
                           materials=synthetic_materials()[:1])[0]
    query = episode.query()
    for name in ("marker_disp_m", "marker_valid", "force_n", "depth_m"):
        assert not hasattr(query, name)
