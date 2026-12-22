"""Validation-only preprocessing comparison for WarmWords, Dec 2026.

Usage: python preprocessing_checks.py /path/to/elec872-WarmWords
Runs on the repository's supplied processed train and validation splits.
Uses the same fixed logistic-regression settings in all variants.
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd


CHECKS = ("default", "preserve_case", "remove_punctuation", "normalize_unicode_space")


def punctuation_to_space(text):
    return "".join(
        " " if unicodedata.category(c).startswith("P") and c not in {"'", "\u2019"} else c
        for c in text
    )


def normalize_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def transform(text, variant):
    if variant == "remove_punctuation":
        return text.map(punctuation_to_space)
    if variant == "normalize_unicode_space":
        return text.map(normalize_text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("--output", type=Path, default=Path("preprocessing_checks.json"))
    args = parser.parse_args()
    root = args.repository.resolve(strict=True)
    sys.path.insert(0, str(root / "src"))
    from train_tfidf import make_pipe, metrics
    from common import MECHS

    train, val = [
        pd.read_csv(root / "data" / "processed" / f"{s}.csv") for s in ("train", "val")
    ]
    settings = json.loads((root / "results" / "tfidf_lr_val.json").read_text())
    observed = {}
    for variant in CHECKS:
        xtr = transform(train.response_post, variant)
        xval = transform(val.response_post, variant)
        scores = {}
        for mech in MECHS:
            pipe = make_pipe(settings[mech]["C"])
            if variant == "preserve_case":
                pipe.set_params(feats__word__lowercase=False, feats__char__lowercase=False)
            pipe.fit(xtr, train[mech])
            scores[mech] = metrics(val[mech], pipe.predict(xval))["macro_f1"]
        observed[variant] = {
            "by_mechanism": scores,
            "mean": sum(scores.values()) / len(MECHS),
            "train_texts_changed": int((xtr != train.response_post).sum()),
            "validation_texts_changed": int((xval != val.response_post).sum()),
        }
        print(variant, [round(scores[k], 6) for k in MECHS], round(observed[variant]["mean"], 6), flush=True)
    args.output.write_text(json.dumps(observed, indent=2) + "\n")


if __name__ == "__main__":
    main()
