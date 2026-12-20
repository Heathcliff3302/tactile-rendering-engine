"""Training-only model selection for the current matrix."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tre_config import param
from benchmark.provenance import digest, require, read, verified
from benchmark.run_m0prime import EPISODES, HELDOUT_MATERIALS
from episode_contract import EpisodeV2
from tools.s2_models import AnalyticR2, ResidualR2
from tools.s2r3_models import FEATURES, fixed_optics, regression, stroke_rows


def files():
    return {f: hashlib.sha256((PROJECT/"tools"/f).read_bytes()).hexdigest()
            for f in ("s2r3_models.py", "s2r3_dev.py")}


def run():
    sources = files()
    fp = verified(EPISODES)
    spec = read(EPISODES.parent/"matrix.json")["spec"]
    train = [key for key, _ in spec["order"] if key.split("__")[0] not in HELDOUT_MATERIALS]
    require(len(train) == param("matrix.split_sizes")["heldout_material"][0], "incomplete training set")
    names = sorted(key for key in train if "__ballstroke_" in key)
    groups = sorted({k.split("__")[0] for k in names})
    require(len(groups) == param("matrix.training_groups") and len(names) == param("matrix.training_strokes"), "unexpected training strokes")
    labels, rows = [], []
    with fixed_optics():
        base = AnalyticR2()
        for key in names:
            ep = EpisodeV2.load(EPISODES/key)
            require(ep.a.material_id not in HELDOUT_MATERIALS and ep.action_type == "stroke",
                    "invalid development sample")
            x, r = stroke_rows(ep, base)
            require(len(r) > 0 and ep.out.marker_valid.all(), "invalid contact markers")
            labels.extend([ep.a.material_id] * len(r))
            rows.append((x, r))
    labels = np.asarray(labels)
    residual = np.vstack([r for _, r in rows])
    designs = {key: np.vstack([x[key] for x, _ in rows]) for key in FEATURES}
    folds = []
    pooled = {k: 0.0 for k in ("analytic", *FEATURES)}
    for group in groups:
        val = labels == group
        model = ResidualR2()
        mean, basis = model._fit_marker_basis(residual[~val])
        coeff = (residual[~val] - mean) @ basis
        errors = {"analytic": residual[val]}
        for key, x in designs.items():
            offset, scale, w = regression(x[~val], coeff, model.ridge)
            pred = ((x[val] - offset) / scale @ w) @ basis.T + mean
            errors[key] = residual[val] - pred
        rmse = {}
        for k, e in errors.items():
            pooled[k] += float(np.sum(e**2))
            rmse[k] = float(np.sqrt(np.mean(e**2)))
        folds.append(dict(excluded=group, n_train=int((~val).sum()), n_val=int(val.sum()),
                          k=basis.shape[1], rmse_px=rmse))
        print(group, rmse, flush=True)
    scores = {k: float(np.sqrt(s/residual.size)) for k, s in pooled.items()}
    selected = min(FEATURES, key=lambda k: scores[k])
    require(files() == sources and verified(EPISODES) == fp, "development inputs changed")
    result = dict(schema="s2-r3-selection/v1", training_episodes=len(train), strokes=names,
                  matrix_sha256=fp["sha256"], files=sources, folds=folds, ridge=model.ridge,
                  energy=model.marker_energy, pooled_px=scores, selected=selected,
                  selection_rule="minimum pooled contact pixel RMSE, leave one training material out")
    result["digest"] = digest(result)
    dest = PROJECT/"experiments/s2-r3/development.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        require(result == read(dest), "different selection already recorded")
    else:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(selected, scores)


if __name__ == "__main__":
    run()
