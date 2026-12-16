"""Merge the three EPITOME Reddit files into one table and make a fixed train/val/test split.

Output: data/processed/{train,val,test}.csv with columns
  sp_id, rp_id, seeker_post, response_post,
  emotional_reactions, interpretations, explorations   (levels 0/1/2)
  er_rationale, int_rationale, exp_rationale           (annotated evidence spans, '|' separated)
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import RAW, PROC, MECHS, MECH_FILES, SEED

RAT_COLS = {"emotional_reactions": "er_rationale", "interpretations": "int_rationale",
            "explorations": "exp_rationale"}


def load_merged():
    frames = []
    for m in MECHS:
        d = pd.read_csv(RAW / MECH_FILES[m])
        d = d.rename(columns={"level": m, "rationales": RAT_COLS[m]})
        frames.append(d)
    base = frames[0]
    for d, m in zip(frames[1:], MECHS[1:]):
        # The three files are row-aligned on (sp_id, rp_id); verify, then attach columns.
        assert (base[["sp_id", "rp_id"]].values == d[["sp_id", "rp_id"]].values).all()
        base[m] = d[m].values
        base[RAT_COLS[m]] = d[RAT_COLS[m]].values
    n0 = len(base)
    base = base.drop_duplicates(["sp_id", "rp_id"], keep="first").reset_index(drop=True)
    for c in ["seeker_post", "response_post"]:
        base[c] = base[c].astype(str).str.strip()
    print(f"Merged {n0} rows -> {len(base)} unique (seeker, response) pairs")
    return base


def split(df):
    """70/15/15 split, grouped by seeker post (no seeker in two splits),
    stratified on the joint label so rare classes appear in every split."""
    strat = df[MECHS].astype(str).agg("".join, axis=1)
    # collapse very rare joint labels into a bucket so stratification works
    vc = strat.value_counts()
    strat = strat.where(strat.map(vc) >= 20, "rare")
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    folds = [te for _, te in sgkf.split(df, strat, groups=df["sp_id"])]
    test_idx = [i for f in folds[:3] for i in f]
    val_idx = [i for f in folds[3:6] for i in f]
    train_idx = [i for f in folds[6:] for i in f]
    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]


if __name__ == "__main__":
    PROC.mkdir(parents=True, exist_ok=True)
    df = load_merged()
    tr, va, te = split(df)
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        d.to_csv(PROC / f"{name}.csv", index=False)
        dist = {m: d[m].value_counts().sort_index().to_dict() for m in MECHS}
        print(f"{name:5s} n={len(d):4d}  {dist}")
