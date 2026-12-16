"""Method 1: TF-IDF (word + char n-grams) + class-balanced Logistic Regression, one per mechanism.
C is chosen on the validation set by macro-F1."""
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import PROC, MODELS, MECHS, SEED, metrics, save_results


def make_pipe(C):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED)
    return Pipeline([("feats", feats), ("clf", clf)])


if __name__ == "__main__":
    tr, va = pd.read_csv(PROC / "train.csv"), pd.read_csv(PROC / "val.csv")
    pipes, val_res = {}, {}
    for m in MECHS:
        best = None
        for C in [0.1, 0.3, 1, 3, 10]:
            p = make_pipe(C).fit(tr.response_post, tr[m])
            r = metrics(va[m], p.predict(va.response_post))
            print(f"{m:20s} C={C:<4} val macroF1={r['macro_f1']:.3f}")
            if best is None or r["macro_f1"] > best[0]["macro_f1"]:
                best = (r, p, C)
        val_res[m] = {**best[0], "C": best[2]}
        pipes[m] = best[1]
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipes, MODELS / "tfidf_lr.joblib")
    save_results("tfidf_lr", "val", val_res)
