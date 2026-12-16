"""Model reliance on highlighted words: remove the top-highlighted words vs the same number of random words.

This complements rationale_agreement.py. Agreement with human rationales shows the highlights are
*plausible*. This test asks whether the model actually *relies* on them, following the
comprehensiveness idea in ERASER (DeYoung et al., ACL 2020): if the explanation is faithful,
deleting the highlighted words should lower the prediction more than deleting random words.

For each model, mechanism and test reply with a predicted expected level >= 0.5 for that mechanism
(there must be something to remove):
  ranking  = occlusion importance (the explanation shown in the app)
  for each fraction f in {0.1, 0.2, 0.5}: k = max(1, round(f * n_words))
    drop_top    = E[level | full reply] - E[level | reply without top-k words]
    drop_random = same, averaged over R random sets of k words
Reported: mean drop_top, mean drop_random, their difference, and a paired Wilcoxon test over replies.

Caveat: occlusion importance is itself computed by deleting single words, so for k = 1 the test is
partly circular. Larger k checks whether the single-word ranking still identifies what the model
relies on when several words are removed together.

Output: results/explanation_reliance.json, results/explanation_reliance.md
usage: python explanation_reliance.py [--limit N] [--random_draws 5]
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import PROC, RESULTS, MECHS, MECH_NAMES, SEED
from models import PREDICTORS, DISPLAY, expected_level

FRACS = [0.1, 0.2, 0.5]
MAX_WORDS = 120  # same cap as the occlusion explainer


def drop_words(words, idx):
    idx = set(idx)
    return " ".join(w for i, w in enumerate(words) if i not in idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max replies per mechanism (quick runs)")
    ap.add_argument("--random_draws", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    te = pd.read_csv(PROC / "test.csv")
    out = {}
    for key, cls in PREDICTORS.items():
        try:
            p = cls()
        except FileNotFoundError:
            print(f"skip {key}: not trained")
            continue
        out[key] = {}
        base = p.predict(te.seeker_post.tolist(), te.response_post.tolist())
        expl_cache = {}
        for m in MECHS:
            e_full = expected_level(base[m])
            idx = [i for i in np.where(e_full >= 0.5)[0] if len(te.response_post[i].split()) >= 3]
            idx = idx[: args.limit]
            res = {f: {"top": [], "rand": []} for f in FRACS}
            for i in idx:
                seeker, resp = te.seeker_post[i], te.response_post[i]
                words = resp.split()[:MAX_WORDS]
                if i not in expl_cache:
                    expl_cache[i] = p.explain(seeker, resp)
                scores = np.array([s for _, s in expl_cache[i][m]])
                order = np.argsort(-scores, kind="stable")
                variants, tags = [], []
                for f in FRACS:
                    k = max(1, round(f * len(words)))
                    variants.append(drop_words(words, order[:k]))
                    tags.append((f, "top"))
                    for _ in range(args.random_draws):
                        variants.append(drop_words(words, rng.choice(len(words), k, replace=False)))
                        tags.append((f, "rand"))
                full = float(expected_level(p.predict([seeker], [" ".join(words)])[m])[0])
                pv = expected_level(p.predict([seeker] * len(variants), variants)[m])
                for f in FRACS:
                    top = [full - pv[j] for j, t in enumerate(tags) if t == (f, "top")]
                    rnd = [full - pv[j] for j, t in enumerate(tags) if t == (f, "rand")]
                    res[f]["top"].append(top[0])
                    res[f]["rand"].append(float(np.mean(rnd)))
            out[key][m] = {"n": len(idx)}
            for f in FRACS:
                top, rnd = np.array(res[f]["top"]), np.array(res[f]["rand"])
                pval = float(wilcoxon(top, rnd).pvalue) if len(top) > 0 and np.any(top != rnd) else float("nan")
                out[key][m][str(f)] = {"drop_top": float(top.mean()) if len(top) else float("nan"),
                                       "drop_random": float(rnd.mean()) if len(rnd) else float("nan"),
                                       "p_wilcoxon": pval}
                print(f"{key:13s} {m:20s} f={f:<4} n={len(top):3d} drop_top={top.mean():.3f} "
                      f"drop_random={rnd.mean():.3f} p={pval:.2g}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "explanation_reliance.json").write_text(json.dumps(out, indent=2))
    lines = ["Model reliance on highlighted words (test set). Mean drop in expected level (0-2) when the "
             "top-k highlighted words vs k random words are removed; k = fraction of reply words. "
             "Paired Wilcoxon p over replies.", "",
             "| Model | Mechanism | n | " + " | ".join(f"top / random @{int(f * 100)}% (p)" for f in FRACS) + " |",
             "|---|---|---|" + "---|" * len(FRACS)]
    for key, res in out.items():
        for m in MECHS:
            r = res[m]
            cells = [f"{r[str(f)]['drop_top']:.2f} / {r[str(f)]['drop_random']:.2f} ({r[str(f)]['p_wilcoxon']:.1g})"
                     for f in FRACS]
            lines.append(f"| {DISPLAY[key]} | {MECH_NAMES[m]} | {r['n']} | " + " | ".join(cells) + " |")
    (RESULTS / "explanation_reliance.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
