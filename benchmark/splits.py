"""Train / test splits. Held-out splits are the point: the engine must render
materials and contact locations it was not fitted on."""

from __future__ import annotations
from tre_config import param

import numpy as np


def split_by_material(episodes, test_material_ids):
    test_ids = set(test_material_ids)
    train = [e for e in episodes if e.material.material_id not in test_ids]
    test = [e for e in episodes if e.material.material_id in test_ids]
    _require_nonempty(train, test, "material")
    return train, test


def split_by_tag(episodes, key, test_values):
    test_values = set(test_values)
    missing = [e.episode_id for e in episodes if key not in e.tags]
    if missing:
        raise ValueError(f"{len(missing)} episodes lack tag {key!r}, e.g. {missing[0]}")
    train = [e for e in episodes if e.tags[key] not in test_values]
    test = [e for e in episodes if e.tags[key] in test_values]
    _require_nonempty(train, test, key)
    return train, test


def random_split(episodes, test_fraction=param("validation.test_fraction"), seed=param("validation.seed")):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_test = max(1, int(round(test_fraction * len(episodes))))
    test_idx = set(order[:n_test].tolist())
    train = [e for i, e in enumerate(episodes) if i not in test_idx]
    test = [e for i, e in enumerate(episodes) if i in test_idx]
    _require_nonempty(train, test, "random")
    return train, test


def _require_nonempty(train, test, name):
    if not train or not test:
        raise ValueError(f"split by {name} left an empty side ({len(train)} train / {len(test)} test)")
    overlap = {e.episode_id for e in train} & {e.episode_id for e in test}
    if overlap:
        raise ValueError(f"episodes on both sides of the split: {sorted(overlap)[:3]}")
