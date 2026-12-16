"""Analyse the user-study logs written by app_pages/study.py.

usage:
  python analyze_study.py                       # model-based analysis + questionnaire summary
  python analyze_study.py --export-blind        # also write a blind human-rating sheet
  python analyze_study.py --ratings FILE.csv    # merge filled-in human ratings and analyse them

Main question: do replies improve more (draft -> final) when people see the tool's feedback
than when they revise without it? Each participant has 2 posts per condition, so the unit of
analysis is the participant: we average the improvement per participant and condition, report every
participant's values, and run a paired Wilcoxon signed-rank test across participants
(feedback vs control; scipy chooses the exact distribution for small samples; zero differences are
dropped). With few participants the attainable p-values are coarse (e.g. with 5 non-zero, untied
differences the smallest two-sided exact p is 0.0625), so read the per-participant table and the
effect sizes first and treat p as descriptive.

Outcome measures:
  - PRIMARY: blind human ratings (--ratings). Raters see the seeker post and one reply at a time,
    use the fixed EPITOME 0/1/2 rubric per mechanism, rate independently, and do not know the
    condition or whether a reply is a draft or a final version.
  - SECONDARY: each model's total score (sum of the three expected levels, 0-6). Model scores rising
    after people follow that model's feedback shows they moved its score, not that empathy improved.
Outputs go to results/study/.
"""
import argparse
import json
import random
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import ROOT, RESULTS, MECHS
from models import DISPLAY

LOG_DIR = ROOT / "data" / "study_logs"
OUT = RESULTS / "study"
PROMPTS = ROOT / "data" / "study_prompts.csv"


def load_logs():
    recs = []
    for f in sorted(LOG_DIR.glob("*.jsonl")):
        recs += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return recs


def trials(recs):
    """One row per (participant, post): draft vs final text and scores."""
    rows = {}
    for r in recs:
        if r["event"] not in ("draft", "final", "check"):
            continue
        key = (r["pid"], r["prompt_id"])
        row = rows.setdefault(key, {"pid": r["pid"], "prompt_id": r["prompt_id"], "condition": r["condition"],
                                    "n_checks": 0})
        if r["event"] == "check":
            continue
        tag = r["event"]
        row[f"{tag}_text"] = r["text"]
        row[f"{tag}_seconds"] = r["seconds"]
        for model, s in r["scores"].items():
            for m in MECHS:
                row[f"{tag}_{model}_{m}"] = s[m]
            row[f"{tag}_{model}_total"] = sum(s[m] for m in MECHS)
        if tag == "final":
            row["n_checks"] = r.get("n_checks", 0)
    df = pd.DataFrame(rows.values())
    df = df[df.final_text.notna()] if "final_text" in df else df.iloc[0:0]
    if len(df):
        df["edit_similarity"] = [SequenceMatcher(None, a, b).ratio() for a, b in zip(df.draft_text, df.final_text)]
        df["draft_words"] = df.draft_text.str.split().str.len()
        df["final_words"] = df.final_text.str.split().str.len()
    return df


def per_participant(df, measure):
    """Mean improvement (final - draft) per participant and condition."""
    d = df.assign(delta=df[f"final_{measure}"] - df[f"draft_{measure}"])
    per = d.pivot_table(index="pid", columns="condition", values="delta", aggfunc="mean")
    per = per.reindex(columns=["feedback", "control"]).dropna()
    return per.assign(difference=per["feedback"] - per["control"])


def paired_test(df, measure):
    """Participant-level summary + Wilcoxon signed-rank (feedback vs control)."""
    per = per_participant(df, measure)
    diff = per["difference"]
    out = {"measure": measure, "n_participants": len(per), "n_nonzero_diff": int((diff != 0).sum()),
           "mean_delta_feedback": float(per["feedback"].mean()) if len(per) else np.nan,
           "mean_delta_control": float(per["control"].mean()) if len(per) else np.nan,
           "median_difference": float(diff.median()) if len(per) else np.nan,
           "n_feedback_better": int((diff > 0).sum()), "n_control_better": int((diff < 0).sum())}
    if out["n_nonzero_diff"] >= 1:
        res = wilcoxon(per["feedback"], per["control"])
        out.update(wilcoxon_W=float(res.statistic), p_value=float(res.pvalue))
    else:
        out.update(wilcoxon_W=np.nan, p_value=np.nan)
    return out


def export_blind(df):
    """Shuffle all draft and final replies into one sheet without condition/version info."""
    prompts = pd.read_csv(PROMPTS).set_index("prompt_id").seeker_post
    items = []
    for _, r in df.iterrows():
        for ver in ("draft", "final"):
            items.append({"pid": r.pid, "prompt_id": r.prompt_id, "condition": r.condition, "version": ver,
                          "seeker_post": prompts[r.prompt_id], "reply": r[f"{ver}_text"]})
    random.Random(872).shuffle(items)
    key = pd.DataFrame(items)
    key.insert(0, "item_id", [f"R{i:03d}" for i in range(len(key))])
    sheet = key[["item_id", "seeker_post", "reply"]].copy()
    for m in MECHS:
        sheet[m] = ""  # raters fill 0 / 1 / 2
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(OUT / "blind_rating_sheet.csv", index=False)
    key[["item_id", "pid", "prompt_id", "condition", "version"]].to_csv(OUT / "blind_rating_key.csv", index=False)
    print(f"wrote {len(sheet)} items -> {OUT / 'blind_rating_sheet.csv'} (keep blind_rating_key.csv hidden from raters)")


def merge_ratings(df, path):
    """Ratings CSV: item_id + the three mechanism columns (0/1/2). If several raters, one file per rater
    concatenated with a 'rater' column; ratings are averaged."""
    rat = pd.read_csv(path)
    key = pd.read_csv(OUT / "blind_rating_key.csv")
    rat = rat.merge(key, on="item_id")
    agg = rat.groupby(["pid", "prompt_id", "version"])[MECHS].mean().reset_index()
    agg = agg.assign(total=agg[MECHS].sum(axis=1))
    wide = agg.pivot_table(index=["pid", "prompt_id"], columns="version", values="total").reset_index()
    wide = wide.rename(columns={"draft": "draft_human_total", "final": "final_human_total"})
    if "rater" in rat and rat.rater.nunique() >= 2:
        from sklearn.metrics import cohen_kappa_score
        r1, r2 = sorted(rat.rater.unique())[:2]
        a = rat[rat.rater == r1].set_index("item_id")
        b = rat[rat.rater == r2].set_index("item_id")
        common = a.index.intersection(b.index)
        for m in MECHS:
            k = cohen_kappa_score(a.loc[common, m], b.loc[common, m], weights="quadratic")
            print(f"inter-rater weighted kappa {m}: {k:.3f}")
    return df.merge(wide, on=["pid", "prompt_id"], how="left")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-blind", action="store_true")
    ap.add_argument("--ratings")
    args = ap.parse_args()

    recs = load_logs()
    df = trials(recs)
    if df.empty:
        raise SystemExit(f"No completed trials in {LOG_DIR}")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{df.pid.nunique()} participants, {len(df)} completed trials")

    if args.export_blind:
        export_blind(df)

    models = sorted({c.split("_", 1)[1].rsplit("_total", 1)[0] for c in df.columns
                     if c.startswith("draft_") and c.endswith("_total")})
    measures = [f"{m}_total" for m in models]
    if args.ratings:
        df = merge_ratings(df, args.ratings)
        measures.insert(0, "human_total")  # primary outcome
    else:
        print("NOTE: no --ratings given. Model scores below are SECONDARY outcomes; the primary outcome "
              "is the blind human rating.")
    df.to_csv(OUT / "trials.csv", index=False)

    tests = pd.DataFrame([paired_test(df, m) for m in measures])
    tests["measure"] = tests.measure.map(lambda s: DISPLAY.get(s.rsplit("_total", 1)[0], "Blind human rating" if s == "human_total" else s))
    print("\nImprovement (final - draft) in total empathy score, mean per participant:")
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    tests.to_csv(OUT / "improvement_tests.csv", index=False)
    for m in measures:
        name = "human" if m == "human_total" else m.rsplit("_total", 1)[0]
        per_participant(df, m).round(3).to_csv(OUT / f"per_participant_{name}.csv")
    print("Per-participant improvements written to results/study/per_participant_*.csv "
          "(report these; with few participants p-values are coarse).")

    beh = df.groupby("condition")[["final_seconds", "n_checks", "edit_similarity", "draft_words", "final_words"]].mean()
    print("\nBehaviour by condition (means):")
    print(beh.round(2).to_string())
    beh.to_csv(OUT / "behaviour.csv")

    q = [r for r in recs if r["event"] == "questionnaire"]
    if q:
        sus = pd.Series([r["sus_score"] for r in q])
        cust = pd.DataFrame([r["custom"] for r in q])
        print(f"\nSUS: mean {sus.mean():.1f}, SD {sus.std():.1f}, n={len(sus)}  (68 = average usability)")
        print("Custom items (1-5), mean / SD:")
        print(cust.agg(["mean", "std"]).T.round(2).to_string())
        pd.DataFrame({"pid": [r["pid"] for r in q], "sus": sus, **cust}).to_csv(OUT / "questionnaire.csv", index=False)
        comments = [f"{r['pid']}: {r['comment']}" for r in q if r.get("comment", "").strip()]
        (OUT / "comments.txt").write_text("\n".join(comments) + "\n")
    print(f"\nTables written to {OUT}")
