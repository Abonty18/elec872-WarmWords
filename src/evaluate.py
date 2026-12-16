"""Evaluate all trained models on the held-out test set and write a comparison table.

Also reports a majority-class baseline and per-mechanism macro-F1, so the three methods
can be compared directly. Output: results/comparison.md, results/<model>_test.json
"""
import numpy as np
import pandas as pd

from common import PROC, RESULTS, MECHS, MECH_NAMES, metrics, save_results
from models import PREDICTORS, DISPLAY

if __name__ == "__main__":
    te = pd.read_csv(PROC / "test.csv")
    tr = pd.read_csv(PROC / "train.csv")
    rows = []

    maj = {m: metrics(te[m], np.full(len(te), tr[m].mode()[0])) for m in MECHS}
    save_results("majority", "test", maj)
    rows.append(("Majority class", maj))

    for key, cls in PREDICTORS.items():
        try:
            p = cls()
        except FileNotFoundError:
            print(f"skip {key}: not trained")
            continue
        probs = p.predict(te.seeker_post.tolist(), te.response_post.tolist())
        res = {m: metrics(te[m], probs[m].argmax(1)) for m in MECHS}
        save_results(key, "test", res)
        rows.append((DISPLAY[key], res))

    hdr = "| Model | " + " | ".join(MECH_NAMES[m] for m in MECHS) + " | Mean |"
    lines = ["Test-set macro-F1 (accuracy in parentheses)", "", hdr, "|" + "---|" * (len(MECHS) + 2)]
    for name, res in rows:
        cells = [f"{res[m]['macro_f1']:.3f} ({res[m]['accuracy']:.2f})" for m in MECHS]
        mean = np.mean([res[m]["macro_f1"] for m in MECHS])
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {mean:.3f} |")
    # Per-class detail: the "weak" (level 1) class is rare, so macro-F1 alone hides how badly it is handled.
    lines += ["", "Per-class precision / recall / F1 on the test set (support = number of test examples)", ""]
    for m in MECHS:
        lines += [f"**{MECH_NAMES[m]}**", "", "| Model | Level | Support | Precision | Recall | F1 |",
                  "|---|---|---|---|---|---|"]
        for name, res in rows[1:]:
            r = res[m]
            for lvl in range(3):
                lines.append(f"| {name} | {lvl} | {r['support'][lvl]} | {r['per_class_precision'][lvl]:.2f} | "
                             f"{r['per_class_recall'][lvl]:.2f} | {r['per_class_f1'][lvl]:.2f} |")
        lines.append("")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
