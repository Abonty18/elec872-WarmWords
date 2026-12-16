"""Seed variance + bootstrap confidence intervals for the test-set comparison.

Seed 42 = the main models (models/); extra seeds come from run_seeds.sh (results/seeds/*.npz).
All seeds share the same data split, so the variance reflects initialisation and data order only.
TF-IDF + LR is deterministic, so it has one run.

Reports:
  1. macro-F1 per mechanism: mean ± SD over seeds
  2. 95% bootstrap CI (2,000 resamples of the 455 test examples) of the seed-averaged macro-F1
  3. paired bootstrap of the difference between models (same resamples), with the share of
     resamples in which the first model is better
Output: results/seed_summary.md, results/seed_summary.json
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from common import PROC, RESULTS, MECHS, MECH_NAMES, SEED
from models import PREDICTORS, DISPLAY

N_BOOT = 2000
ORDER = ["tfidf_lr", "bilstm_attn", "roberta_reply", "roberta"]


def macro_f1_batch(y, pred, idx):
    """Macro-F1 (labels 0,1,2) for many bootstrap index sets at once. y, pred: (n,), idx: (B, n)."""
    yt, yp = y[idx], pred[idx]
    f1s = []
    for c in range(3):
        tp = ((yt == c) & (yp == c)).sum(1)
        fp = ((yt != c) & (yp == c)).sum(1)
        fn = ((yt == c) & (yp != c)).sum(1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return np.mean(f1s, 0)


def load_runs(te):
    """{model: [ {mech: predicted labels} per seed ]}"""
    runs = {}
    for key in ORDER:
        seeds = []
        try:
            p = PREDICTORS[key]()
            probs = p.predict(te.seeker_post.tolist(), te.response_post.tolist())
            seeds.append((SEED, {m: probs[m].argmax(1) for m in MECHS}))
            del p
        except FileNotFoundError:
            print(f"skip {key}: main model not trained")
            continue
        for f in sorted((RESULTS / "seeds").glob(f"{key}_s*.npz")):
            d = np.load(f)
            seeds.append((int(f.stem.rsplit("_s", 1)[1]), {m: d[m].argmax(1) for m in MECHS}))
        runs[key] = seeds
        print(f"{key}: seeds {[s for s, _ in seeds]}")
    return runs


if __name__ == "__main__":
    te = pd.read_csv(PROC / "test.csv")
    y = {m: te[m].values for m in MECHS}
    runs = load_runs(te)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(te), size=(N_BOOT, len(te)))

    # boot[key][mech] = (N_BOOT,) seed-averaged macro-F1 per resample; plus the mean over mechanisms
    boot, point, sd, nseeds = {}, {}, {}, {}
    for key, seeds in runs.items():
        boot[key], point[key], sd[key] = {}, {}, {}
        nseeds[key] = len(seeds)
        for m in MECHS:
            per_seed_full = [macro_f1_batch(y[m], pr[m], np.arange(len(te))[None])[0] for _, pr in seeds]
            point[key][m], sd[key][m] = float(np.mean(per_seed_full)), float(np.std(per_seed_full, ddof=1)) if len(seeds) > 1 else 0.0
            boot[key][m] = np.mean([macro_f1_batch(y[m], pr[m], idx) for _, pr in seeds], 0)
        per_seed_mean = [np.mean([macro_f1_batch(y[m], pr[m], np.arange(len(te))[None])[0] for m in MECHS]) for _, pr in seeds]
        point[key]["mean"] = float(np.mean(per_seed_mean))
        sd[key]["mean"] = float(np.std(per_seed_mean, ddof=1)) if len(seeds) > 1 else 0.0
        boot[key]["mean"] = np.mean([boot[key][m] for m in MECHS], 0)

    cols = MECHS + ["mean"]
    name = lambda c: MECH_NAMES.get(c, "Mean")
    lines = [f"Test macro-F1 over seeds (mean ± SD across seeds; [95% bootstrap CI of the seed-averaged score, "
             f"{N_BOOT} resamples]). Seeds per model in parentheses.", "",
             "| Model | " + " | ".join(name(c) for c in cols) + " |", "|---|" + "---|" * len(cols)]
    out = {"n_boot": N_BOOT, "models": {}, "differences": {}}
    for key in runs:
        cells = []
        out["models"][key] = {"n_seeds": nseeds[key]}
        for c in cols:
            lo, hi = np.percentile(boot[key][c], [2.5, 97.5])
            cells.append(f"{point[key][c]:.3f} ± {sd[key][c]:.3f} [{lo:.3f}, {hi:.3f}]")
            out["models"][key][c] = {"mean": point[key][c], "sd": sd[key][c], "ci": [float(lo), float(hi)]}
        lines.append(f"| {DISPLAY[key]} ({nseeds[key]}) | " + " | ".join(cells) + " |")

    lines += ["", "Paired bootstrap of differences in seed-averaged macro-F1 (row model minus column model): "
              "mean difference [95% CI], and % of resamples where the row model is better.", "",
              "| Comparison | " + " | ".join(name(c) for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for a, b in combinations(list(runs), 2):
        a, b = (b, a) if ORDER.index(a) < ORDER.index(b) else (a, b)
        cells = []
        out["differences"][f"{a}-{b}"] = {}
        for c in cols:
            d = boot[a][c] - boot[b][c]
            lo, hi = np.percentile(d, [2.5, 97.5])
            cells.append(f"{point[a][c] - point[b][c]:+.3f} [{lo:+.3f}, {hi:+.3f}] ({(d > 0).mean():.0%})")
            out["differences"][f"{a}-{b}"][c] = {"diff": point[a][c] - point[b][c], "ci": [float(lo), float(hi)],
                                                 "p_better": float((d > 0).mean())}
        lines.append(f"| {DISPLAY[a]} − {DISPLAY[b]} | " + " | ".join(cells) + " |")

    (RESULTS / "seed_summary.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "seed_summary.json").write_text(json.dumps(out, indent=2))
    print("\n".join(lines))
