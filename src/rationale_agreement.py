"""Human-rationale agreement: do the models' word highlights resemble the human rationales?

NOTE: this measures *plausibility* (agreement with what humans marked), NOT *faithfulness*
(whether those words actually drive the model's prediction). For model reliance see
explanation_reliance.py. Original EPITOME (Sharma et al., 2020) already evaluates its own
rationale extraction against these annotations; this script applies the same idea to post-hoc
occlusion explanations of three different model types.

EPITOME annotators marked the exact spans in each reply that express each mechanism
(the `*_rationale` columns, '|'-separated). The prototype shows users which words drove the score
(leave-one-word-out occlusion). If those highlights do not match what humans consider
empathic, the feedback could mislead users. This script measures the agreement.

For every test reply with level > 0 and a non-empty rationale, per mechanism and per model:
  - gold   = reply words that fall inside a human rationale span
  - scores = occlusion importance of each word (drop in expected level when the word is removed)
  metrics:
  - P@k    : precision of the top-k words, with k = number of gold words (= recall@k, = R-precision)
  - AUPRC  : average precision of the word ranking against gold
  - random : expected P@k of a random ranking (= gold fraction), as a reference

Output: results/rationale_agreement.json, results/rationale_agreement.md
usage: python rationale_agreement.py [--limit N]
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import PROC, RESULTS, MECHS, MECH_NAMES
from models import PREDICTORS, DISPLAY

RAT = {"emotional_reactions": "er_rationale", "interpretations": "int_rationale", "explorations": "exp_rationale"}
MAX_WORDS = 120  # same cap as the occlusion explainer


def gold_mask(response, rationale):
    """Boolean per whitespace word of `response`: True if the word overlaps a rationale span."""
    words, spans, pos = [], [], 0
    for w in response.split()[:MAX_WORDS]:
        start = response.index(w, pos)
        words.append((start, start + len(w)))
        pos = start + len(w)
    low = response.lower()
    for s in str(rationale).split("|"):
        s = s.strip()
        if len(s) < 2:
            continue
        i = low.find(s.lower())
        if i >= 0:
            spans.append((i, i + len(s)))
    return np.array([any(a < e and b > s for s, e in spans) for a, b in words])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max examples per mechanism (for quick runs)")
    args = ap.parse_args()

    te = pd.read_csv(PROC / "test.csv")
    cases = {}
    for m in MECHS:
        rows = []
        for _, r in te[(te[m] > 0) & te[RAT[m]].notna()].iterrows():
            g = gold_mask(r.response_post, r[RAT[m]])
            if 0 < g.sum() < len(g):  # need both positives and negatives to rank
                rows.append((r.seeker_post, r.response_post, g))
        cases[m] = rows[: args.limit]
        print(f"{m}: {len(cases[m])} usable test replies")

    out = {}
    for key, cls in PREDICTORS.items():
        try:
            p = cls()
        except FileNotFoundError:
            print(f"skip {key}: not trained")
            continue
        out[key] = {}
        expl_cache = {}
        for m in MECHS:
            pk, ap_, rnd = [], [], []
            for seeker, resp, g in cases[m]:
                if resp not in expl_cache:
                    expl_cache[resp] = p.explain(seeker, resp)
                s = np.array([v for _, v in expl_cache[resp][m]])
                k = int(g.sum())
                top = np.argsort(-s, kind="stable")[:k]
                pk.append(g[top].mean())
                ap_.append(average_precision_score(g, s))
                rnd.append(g.mean())
            out[key][m] = {"n": len(pk), "p_at_k": float(np.mean(pk)), "auprc": float(np.mean(ap_)),
                           "random": float(np.mean(rnd))}
            print(f"{key:12s} {m:20s} P@k={out[key][m]['p_at_k']:.3f} AUPRC={out[key][m]['auprc']:.3f} "
                  f"random={out[key][m]['random']:.3f}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "rationale_agreement.json").write_text(json.dumps(out, indent=2))
    lines = ["Human-rationale agreement of occlusion explanations (test set; plausibility, not faithfulness). "
             "Cells: P@k / AUPRC. Random = expected P@k of a random ranking.", "",
             "| Model | " + " | ".join(MECH_NAMES[m] for m in MECHS) + " |", "|---|" + "---|" * len(MECHS)]
    for key, res in out.items():
        lines.append(f"| {DISPLAY[key]} | " + " | ".join(f"{res[m]['p_at_k']:.3f} / {res[m]['auprc']:.3f}"
                                                           for m in MECHS) + " |")
    any_res = next(iter(out.values()))
    lines.append("| Random | " + " | ".join(f"{any_res[m]['random']:.3f}" for m in MECHS) + " |")
    (RESULTS / "rationale_agreement.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
