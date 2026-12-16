"""Shared constants and helpers for the EPITOME empathy project."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# EPITOME communication mechanisms (Sharma et al., EMNLP 2020)
MECHS = ["emotional_reactions", "interpretations", "explorations"]
MECH_FILES = {
    "emotional_reactions": "emotional-reactions-reddit.csv",
    "interpretations": "interpretations-reddit.csv",
    "explorations": "explorations-reddit.csv",
}
MECH_NAMES = {
    "emotional_reactions": "Emotional Reactions",
    "interpretations": "Interpretations",
    "explorations": "Explorations",
}
MECH_HELP = {
    "emotional_reactions": "Expresses warmth, compassion, concern (e.g. 'I'm so sorry you're going through this').",
    "interpretations": "Shows understanding of the seeker's feelings/experience (e.g. 'It sounds like you feel trapped').",
    "explorations": "Asks about feelings/experiences not yet stated (e.g. 'What happened that made you feel this way?').",
}
LEVELS = ["none", "weak", "strong"]  # 0, 1, 2
SEED = 42


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    prec, rec, _, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "support": sup.tolist(),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def save_results(model_name, split, res):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{model_name}_{split}.json"
    path.write_text(json.dumps(res, indent=2))
    print(f"\n== {model_name} [{split}] ==")
    for m in MECHS:
        r = res[m]
        print(f"{MECH_NAMES[m]:22s} acc={r['accuracy']:.3f}  macroF1={r['macro_f1']:.3f}  "
              f"F1/class={[round(x, 3) for x in r['per_class_f1']]}")
    print(f"{'MEAN':22s} macroF1={np.mean([res[m]['macro_f1'] for m in MECHS]):.3f}")
    return path


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_test_probs(name, seed, probs):
    """Store test-set class probabilities of one extra-seed run: results/seeds/<name>_s<seed>.npz"""
    d = RESULTS / "seeds"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}_s{seed}.npz", **{m: probs[m] for m in MECHS})
