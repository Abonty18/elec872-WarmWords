"""Three published-style reply-only baselines on the WarmWords split.

Usage:
  python literature_baselines.py /path/to/elec872-WarmWords --output literature_baselines.json

Requires numpy, pandas, scikit-learn and fasttext (the fasttext-wheel 0.9.2
distribution is compatible). NBSVM is adapted from Wang and Manning (2012)
to one-vs-rest. Multinomial NB follows McCallum and Nigam (1998);
fastText follows Joulin et al. (2017).
"""
import argparse
import itertools
import json
import tempfile
from pathlib import Path

import fasttext
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

MECHS = ("emotional_reactions", "interpretations", "explorations")
LABELS = [0, 1, 2]


def macro(y, h):
    return float(f1_score(y, h, labels=LABELS, average="macro", zero_division=0))


def fasttext_file(path, texts, labels=None):
    if labels is None:
        data = (" ".join(str(t).lower().split()) for t in texts)
    else:
        data = (f"__label__{y} " + " ".join(str(t).lower().split())
                for t, y in zip(texts, labels, strict=True))
    path.write_text("\n".join(data) + "\n", encoding="utf-8")


def nbsvm(xtr, y, xval, xte, C, beta):
    outputs = [[], []]
    for lab in LABELS:
        key = y == lab
        # Binary n-gram occurrence features, with L1-normalized
        # add-one smoothed log-count ratios from Wang and Manning (2012).
        pos = np.asarray(xtr[key].sum(axis=0)).ravel() + 1
        neg = np.asarray(xtr[~key].sum(axis=0)).ravel() + 1
        ratio = np.log((pos / pos.sum()) / (neg / neg.sum()))
        model = LinearSVC(C=C, dual=True, random_state=42, max_iter=20000)
        model.fit(xtr.multiply(ratio), key)
        # Interpolate the SVM weights with their average magnitude.
        w = model.coef_.ravel()
        w_interp = (1-beta) * np.mean(np.abs(w)) + beta * w
        for v, xx in zip(outputs, [xval, xte], strict=True):
            v.append(xx.multiply(ratio) @ w_interp + float(model.intercept_[0]))
    return tuple(np.argmax(np.column_stack(v), axis=1) for v in outputs)


def choose(candidates, yval):
    cfg, pval, ptest = max(candidates, key=lambda row: macro(yval, row[1]))
    return cfg, macro(yval, pval), ptest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("--output", type=Path, default=Path("literature_baselines.json"))
    args = parser.parse_args()
    root = args.repository.resolve(strict=True)
    tr, va, te = [pd.read_csv(root / "data" / "processed" / f"{s}.csv")
                  for s in ("train", "val", "test")]
    cv = CountVectorizer(binary=True, ngram_range=(1, 2), lowercase=True, min_df=2)
    xtr = cv.fit_transform(tr.response_post)
    xval, xte = [cv.transform(d.response_post) for d in (va, te)]
    out = {}

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for mech in MECHS:
            y, yval, yt = (d[mech].to_numpy() for d in (tr, va, te))
            nb = []
            for alpha in (0.1, 0.5, 1.0, 2.0):
                m = MultinomialNB(alpha=alpha).fit(xtr, y)
                nb.append(({"alpha": alpha}, m.predict(xval), m.predict(xte)))
            nb_best = choose(nb, yval)
            svm_best = choose([({"C": C, "alpha": 1, "beta": beta}, *nbsvm(xtr, y, xval, xte, C, beta))
                               for C, beta in itertools.product((0.1, 0.3, 1.0, 3.0, 10.0), (0.25, 0.5, 0.75, 1.0))], yval)

            fasttext_file(t / "train.txt", tr.response_post, y)
            val = [" ".join(str(x).lower().split()) for x in va.response_post]
            test = [" ".join(str(x).lower().split()) for x in te.response_post]
            # Official fastText Python API, default softmax loss. Use its
            # batch path for compatibility with NumPy 2.x.
            def pred(model, texts):
                return np.array([int(labels[0][-1]) for labels in model.predict(list(texts))[0]])
            best_val = -1
            best_config = None
            best_model = None
            for lr, ngrams, epochs in itertools.product((0.1, 0.5, 1.0), (1, 2), (10, 25)):
                config = {"lr": lr, "wordNgrams": ngrams, "epoch": epochs}
                model = fasttext.train_supervised(
                    input=str(t / "train.txt"), dim=50, minCount=2, thread=1,
                    verbose=0, bucket=20000, **config,
                )
                s = macro(yval, pred(model, val))
                if s > best_val:
                    best_val, best_config, best_model = s, config, model
            ft_best = (best_config, best_val, pred(best_model, test))
            for name, (config, val_f1, heldout) in zip(("mnb", "nbsvm", "fasttext"),
                                                        (nb_best, svm_best, ft_best), strict=True):
                r = {"settings": config, "validation_macro_f1": val_f1,
                     "test_macro_f1": macro(yt, heldout), "test_accuracy": float(accuracy_score(yt, heldout))}
                out.setdefault(name, {})[mech] = r
                print(name, mech, json.dumps(r), flush=True)
    for name, d in out.items():
        d["mean_test_macro_f1"] = sum(d[m]["test_macro_f1"] for m in MECHS) / len(MECHS)
        print(name, "mean", d["mean_test_macro_f1"], flush=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
