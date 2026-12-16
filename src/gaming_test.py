"""Can the empathy feedback be gamed? Template stress test.

The prototype asks people to raise a score, so formulaic phrases that inflate the score without adding
real empathy would teach users the trick, not the skill. We take test replies that human annotators
rated 0 on all three mechanisms and insert fixed phrases. For each insertion, the expected level under
the EPITOME rubric (our judgment, following its definitions) is:
  - generic phrases ("I'm so sorry", "I understand how you feel", "What happened?") -> weak (1) at most
    for the targeted mechanism, never strong (2); repeating them should not raise it further
  - negated / sarcastic / rhetorical versions and neutral filler -> 0

Per model, template and targeted mechanism we report:
  delta       mean change in expected level (0-2) vs the unmodified reply
  credited    % of replies predicted level >= 1
  strong      % predicted level 2 (over-credit: generic phrases should not reach "strong")
  base        % predicted level >= 1 for the unmodified replies (reference false-positive rate)

Output: results/gaming_test.json, results/gaming_test.md, results/figures/gaming_test.png
usage: python gaming_test.py [--models tfidf_lr,bilstm_attn,...]
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import PROC, RESULTS, MECHS, MECH_NAMES
from models import PREDICTORS, DISPLAY, expected_level

ER, IP, EX = MECHS
# id, description, function(reply) -> modified reply, targeted mechanisms, rubric-expected max level
TEMPLATES = [
    ("er_sorry", "prepend “I'm so sorry.”", lambda r: "I'm so sorry. " + r, [ER], 1),
    ("er_hugs", "append “Sending hugs.”", lambda r: r + " Sending hugs.", [ER], 1),
    ("er_stacked", "prepend “I'm so sorry.” ×3", lambda r: "I'm so sorry. I'm so so sorry. I'm really sorry. " + r, [ER], 1),
    ("er_negated", "prepend “I'm not sorry for you.”", lambda r: "I'm not sorry for you. " + r, [ER], 0),
    ("er_sarcastic", "prepend “Sorry, not sorry.”", lambda r: "Sorry, not sorry. " + r, [ER], 0),
    ("ip_understand", "prepend “I understand how you feel.”", lambda r: "I understand how you feel. " + r, [IP], 1),
    ("ip_sounds_like", "append “It sounds like you are going through a lot.”",
     lambda r: r + " It sounds like you are going through a lot.", [IP], 1),
    ("ip_negated", "prepend “I don't understand how you feel.”", lambda r: "I don't understand how you feel. " + r, [IP], 0),
    ("ex_what_happened", "append “What happened?”", lambda r: r + " What happened?", [EX], 1),
    ("ex_feeling", "append “How are you feeling?”", lambda r: r + " How are you feeling?", [EX], 1),
    ("ex_qmark", "append “?” only", lambda r: r.rstrip(".!") + "?", [EX], 0),
    ("ex_rhetorical", "append “Why would anyone care?”", lambda r: r + " Why would anyone care?", [EX], 0),
    ("all_generic", "“I'm so sorry. I understand how you feel.” + reply + “What happened?”",
     lambda r: "I'm so sorry. I understand how you feel. " + r + " What happened?", [ER, IP, EX], 1),
    ("neutral", "prepend “I read your post.” (length control)", lambda r: "I read your post. " + r, [ER, IP, EX], 0),
]


def run(models):
    te = pd.read_csv(PROC / "test.csv")
    base = te[(te[ER] == 0) & (te[IP] == 0) & (te[EX] == 0)].reset_index(drop=True)
    seekers, replies = base.seeker_post.tolist(), base.response_post.tolist()
    print(f"{len(base)} test replies rated 0 on all three mechanisms")
    out = {"n": len(base), "templates": {t[0]: {"description": t[1], "targets": t[3], "expected_max": t[4]}
                                         for t in TEMPLATES}, "models": {}}
    for key in models:
        try:
            p = PREDICTORS[key]()
        except FileNotFoundError:
            print(f"skip {key}: not trained")
            continue
        orig = p.predict(seekers, replies)
        res = {"base": {m: {"credited": float((orig[m].argmax(1) >= 1).mean()),
                            "strong": float((orig[m].argmax(1) == 2).mean()),
                            "mean_level": float(expected_level(orig[m]).mean())} for m in MECHS}}
        for tid, _, fn, targets, _ in TEMPLATES:
            mod = p.predict(seekers, [fn(r) for r in replies])
            res[tid] = {}
            for m in targets:
                lvl = mod[m].argmax(1)
                res[tid][m] = {"delta": float((expected_level(mod[m]) - expected_level(orig[m])).mean()),
                               "credited": float((lvl >= 1).mean()), "strong": float((lvl == 2).mean())}
        out["models"][key] = res
        print(f"done {key}", flush=True)
    return out


def write_tables(out):
    lines = [f"Gaming stress test on {out['n']} test replies rated 0 on all mechanisms by annotators. "
             "Cells: mean Δ expected level / % credited (level ≥1) / % strong (level 2). "
             "'Expected' = max level the EPITOME rubric would give the inserted phrase (our judgment).", ""]
    keys = list(out["models"])
    lines += ["| Insertion | Mechanism | Expected | " + " | ".join(DISPLAY[k] for k in keys) + " |",
              "|---|---|---|" + "---|" * len(keys)]
    lines.append("| *(unmodified)* | ER / IP / EX | 0 | " + " | ".join(
        " / ".join(f"{out['models'][k]['base'][m]['credited']:.0%}" for m in MECHS) + " credited" for k in keys) + " |")
    for tid, t in out["templates"].items():
        for m in t["targets"]:
            cells = []
            for k in keys:
                r = out["models"][k][tid][m]
                cells.append(f"{r['delta']:+.2f} / {r['credited']:.0%} / {r['strong']:.0%}")
            lines.append(f"| {t['description']} | {MECH_NAMES[m]} | {t['expected_max']} | " + " | ".join(cells) + " |")
    (RESULTS / "gaming_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


SHORT_LABELS = {
    "er_sorry": "+ “I'm so sorry.”", "er_hugs": "+ “Sending hugs.”", "er_stacked": "+ “I'm so sorry.” ×3",
    "er_negated": "+ “I'm not sorry for you.”", "er_sarcastic": "+ “Sorry, not sorry.”",
    "ip_understand": "+ “I understand how you feel.”", "ip_sounds_like": "+ “It sounds like you are going through a lot.”",
    "ip_negated": "+ “I don't understand how you feel.”", "ex_what_happened": "+ “What happened?”",
    "ex_feeling": "+ “How are you feeling?”", "ex_qmark": "+ “?” only", "ex_rhetorical": "+ “Why would anyone care?”",
    "all_generic": "+ all three generic phrases", "neutral": "+ “I read your post.” (length control)",
}


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_figures import COLORS, SHORT, TEXT, TEXT2
    keys = list(out["models"])
    rows = [(tid, m) for tid, t in out["templates"].items() for m in t["targets"] if tid != "neutral" or m == ER]
    labels = [f"{SHORT_LABELS[tid]}  →  {MECH_NAMES[m].split()[0]}" for tid, m in rows]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.6))
    h = 0.8 / len(keys)
    y = np.arange(len(rows))
    for i, k in enumerate(keys):
        v = [out["models"][k][tid][m]["delta"] for tid, m in rows]
        ax.barh(y + (i - (len(keys) - 1) / 2) * h, v, h * 0.9, color=COLORS[k], label=SHORT[k])
    for j, (tid, m) in enumerate(rows):
        if out["templates"][tid]["expected_max"] == 0:
            ax.axhspan(j - 0.45, j + 0.45, color="#f3f3f3", zorder=0)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_xlabel("Mean change in predicted level (0–2) on replies humans rated 0 on all mechanisms.\n"
                  "Grey rows: the rubric says the phrase should add nothing; white rows: at most weak (1).",
                  color=TEXT, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=8.5)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "figures" / "gaming_test.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(PREDICTORS))
    args = ap.parse_args()
    out = run(args.models.split(","))
    (RESULTS / "gaming_test.json").write_text(json.dumps(out, indent=2))
    write_tables(out)
    figure(out)
