"""Ablations for the wiring checks L3-G7 and L3-G8.

``shuffle_B``: for each episode, replace **every layer-2-derived input** (``b``, ``b_available``,
``field_ref``, ``pose_body``) by another episode's of the same material (different contact angle or
depth), padded with no-contact frames or truncated to the length. The truth stays the episode's, so
a candidate that truly uses B scores much worse; one that ignores B and reads only t_s or A does not.

``shuffle_memory``: replace contract A's slots 4-8 (damping, recovery, relaxation) by another
non-rigid material's, keeping the contract valid (the donor has beta > 0 and f_rel > 0). Stiffness
and friction are untouched, so only the memory information is destroyed (L3-G8).
"""

from __future__ import annotations

import numpy as np

from episode_contract import contact_b
from episode_contract.material_a import MaterialA

COL = {n: i for i, n in enumerate(contact_b.COLUMN_NAMES)}
MEMORY_SLOTS = ("damping_gain", "damping_rate_exponent", "recovery_time_s", "relaxation_fraction",
                "relaxation_time_s")


def _pad_no_contact(T: int) -> tuple[np.ndarray, np.ndarray]:
    b = np.zeros((T, contact_b.N_COLUMNS))
    avail = np.zeros((T, contact_b.N_COLUMNS), bool)
    b[:, COL["normal_state_none"]] = 1.0
    avail[:, COL["normal_state_none"]] = True
    avail[:, COL["tangential_sliding"]] = True              # not sliding: a true statement
    avail[:, COL["vn_mps"]] = True
    return b, avail


def shuffled_query(ep, donor, rng: np.random.Generator):
    """A QueryV2 with ``ep``'s clock and length but ``donor``'s layer-2 geometry and handle."""
    q = ep.query()
    T = len(q.t_s)
    sb, sa = donor.query().b, donor.query().b_available
    nb, na = _pad_no_contact(T)
    k = min(T, len(sb))
    nb[:k], na[:k] = sb[:k], sa[:k]
    pose = np.array(q.pose_body, copy=True)
    dpose = donor.query().pose_body
    pose[:k] = dpose[:k]
    from dataclasses import replace

    return replace(q, b=nb, b_available=na, pose_body=pose,
                   field_ref=dict(donor.query().field_ref))


def shuffle_B(episodes, rng):
    """Donor mapping: for each episode, another episode of the same material and action type."""
    by_mat: dict[str, list[int]] = {}
    for i, e in enumerate(episodes):
        by_mat.setdefault(f"{e.a.material_id}|{e.action_type}", []).append(i)
    out = []
    for i, e in enumerate(episodes):
        pool = [j for j in by_mat[f"{e.a.material_id}|{e.action_type}"] if j != i]
        if not pool:
            out.append(e.query())
            continue
        out.append(shuffled_query(e, episodes[pool[int(rng.integers(len(pool)))]], rng))
    return out


def shuffle_memory(episodes, rng):
    """A-group shuffle of slots 4-8: the truth is kept, only A's memory parameters move."""
    donors = [e.a for e in episodes if not e.a.get("rigid") and e.a.get("damping_gain")]
    out = []
    for e in episodes:
        if not donors:
            out.append(e.query())
            continue
        d = donors[int(rng.integers(len(donors)))].slots
        slots = dict(e.a.slots)
        for s in MEMORY_SLOTS:
            if d[s].status == "given":
                slots[s] = d[s]
        a2 = MaterialA(e.a.material_id, e.a.name, slots, e.a.notes)
        from dataclasses import replace

        out.append(replace(e.query(), a=a2))
    return out
