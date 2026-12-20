"""The schedule is evaluator-only. A family owns all derived trajectories."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def external(path):
    path = path.resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Use an external plan and a fresh external output directory")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(rows):
    owners, programs = {}, {}
    for row in rows:
        family, split = tuple(row["family"]), row["split"]
        if owners.setdefault(family, split) != split:
            raise ValueError("Family leaked between groups")
        if row["material"] == "rigid":
            programs[family, row["hold_s"]] = split
    return dict(families=dict(Counter(owners.values())), programs=dict(Counter(programs.values())),
                rigid=sum(r["material"] == "rigid" for r in rows),
                challenge=sum(r["material"] != "rigid" for r in rows))


def identifiable(rows, design):
    return len({design["speeds_mps"][r["family"][2]] for r in rows}) > 1


def schedule(cfg):
    if cfg["source"] != "synthetic" or cfg["schema"] != "tre-s3/1":
        raise ValueError("Only a synthetic rehearsal plan is supported")
    design = cfg["design"]
    if cfg.get("protocol") not in (None,"transfer-v2") or (
            ("transfer" in cfg["fit"]) != (cfg.get("protocol") == "transfer-v2")):
        raise ValueError("Candidate and prior descriptor versions disagree")
    if (len(set(design["holds_s"])) != len(design["holds_s"])
            or any(len(set(design[k].values())) != len(design[k])
                   for k in ("positions_m", "depths_m", "speeds_mps"))
            or "rigid" in cfg["cards"] or set(cfg["pairs"]) != {"D3", "D8"}
            or sorted(m for pair in cfg["pairs"].values() for m in pair) != sorted(cfg["cards"])):
        raise ValueError("Duplicate conditions or invalid material pairs")
    dev = set(map(tuple, design["development"]))
    challenge = set(map(tuple, design["challenge"]))
    rows = []
    for family in product(design["positions_m"], design["depths_m"], design["speeds_mps"]):
        pos, _, rate = family
        if pos == design["held_position"]:
            split = "joint" if rate == design["held_speed"] else "position"
        elif rate == design["held_speed"]:
            split = "speed"
        else:
            split = "dev" if family in dev else "train"
        cards = ["rigid"]
        if family in challenge:
            if split == "train":
                raise ValueError("Challenge material in training group")
            cards.extend(cfg["cards"])
        for hold, replica, material in product(design["holds_s"], range(design["replicas"]), cards):
            rows.append(dict(family=family, hold_s=hold, replica=replica, material=material, split=split))
    if summary(rows) != design["expected"]:
        raise ValueError("Unexpected schedule counts")
    if (Counter(r["split"] for r in rows if r["material"] != "rigid")
            != Counter({k:len(cfg["cards"])*len(design["holds_s"])*design["replicas"]
                        for k in ("dev","position","speed","joint")})):
        raise ValueError("Each evaluation block requires one challenge family")
    return rows
