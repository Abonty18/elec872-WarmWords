"""Make report figures from results/*.json -> results/figures/*.png"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MECHS, MECH_NAMES
from models import DISPLAY

FIG = RESULTS / "figures"
MODEL_KEYS = ["tfidf_lr", "bilstm_attn", "roberta_reply", "roberta"]
COLORS = {"tfidf_lr": "#257de0", "bilstm_attn": "#f47230", "roberta_reply": "#00b894", "roberta": "#f2a600",
          "majority": "#b0b0b0"}
TEXT, TEXT2 = "#191919", "#666666"
SHORT = {"tfidf_lr": "TF-IDF + LR", "bilstm_attn": "BiLSTM + Attn", "roberta_reply": "RoBERTa (reply)",
         "roberta": "RoBERTa (post+reply)", "majority": "Majority"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})


def load(name):
    return json.loads((RESULTS / f"{name}_test.json").read_text())


def grouped_bars(ax, series, values, labels_x, width=0.8):
    n = len(series)
    w = width / n
    x = np.arange(len(labels_x))
    for i, s in enumerate(series):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, values[s], w * 0.92, color=COLORS[s], label=SHORT[s])
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=TEXT2, padding=2)
    ax.set_xticks(x, labels_x)
    ax.grid(axis="x", visible=False)


def fig_macro_f1():
    keys = ["majority"] + [k for k in MODEL_KEYS if (RESULTS / f"{k}_test.json").exists()]
    res = {k: load(k) for k in keys}
    vals = {k: [res[k][m]["macro_f1"] for m in MECHS] + [np.mean([res[k][m]["macro_f1"] for m in MECHS])]
            for k in keys}
    fig, ax = plt.subplots(figsize=(9, 4))
    grouped_bars(ax, keys, vals, [MECH_NAMES[m] for m in MECHS] + ["Mean"])
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "macro_f1.png", dpi=200)


def fig_confusion():
    keys = [k for k in MODEL_KEYS if (RESULTS / f"{k}_test.json").exists()]
    fig, axes = plt.subplots(len(keys), 3, figsize=(8.5, 2.7 * len(keys)))
    for r, k in enumerate(keys):
        res = load(k)
        for c, m in enumerate(MECHS):
            cm = np.array(res[m]["confusion"], dtype=float)
            norm = cm / cm.sum(1, keepdims=True).clip(min=1)
            ax = axes[r, c]
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.55 else TEXT)
            ax.set_xticks(range(3), ["0", "1", "2"])
            ax.set_yticks(range(3), ["0", "1", "2"])
            if r == 0:
                ax.set_title(MECH_NAMES[m], color=TEXT)
            if c == 0:
                ax.set_ylabel(f"{SHORT[k]}\ntrue level")
            if r == len(keys) - 1:
                ax.set_xlabel("predicted level")
    fig.suptitle("Test confusion matrices (count, row %)", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png", dpi=200)


def fig_rationale_agreement():
    f = json.loads((RESULTS / "rationale_agreement.json").read_text())
    keys = [k for k in MODEL_KEYS if k in f]
    vals = {k: [f[k][m]["p_at_k"] for m in MECHS] for k in keys}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    grouped_bars(ax, keys, vals, [MECH_NAMES[m] for m in MECHS])
    rnd = [f[keys[0]][m]["random"] for m in MECHS]
    for i, v in enumerate(rnd):
        ax.hlines(v, i - 0.45, i + 0.45, colors=TEXT, linestyles="--", linewidth=1.5,
                  label="Random ranking" if i == 0 else None)
    ax.set_ylabel("Precision@k vs human rationale\n(agreement, not faithfulness)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "rationale_agreement.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_macro_f1()
    fig_confusion()
    fig_rationale_agreement()
    print("saved to", FIG)
