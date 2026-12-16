"""Method 2: BiLSTM with additive attention, trained from scratch, multi-task (3 heads).
Early stopping on mean validation macro-F1."""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import argparse

from common import PROC, MODELS, MECHS, SEED, set_seed, metrics, save_results, save_test_probs
from models import BiLSTMAttn, Vocab

ARCH = dict(emb=200, hidden=128, dropout=0.4)
EPOCHS, BS, LR, PATIENCE = 30, 32, 2e-3, 5


def class_weights(y):
    cnt = np.bincount(y, minlength=3).astype(float) + 1
    w = (cnt.sum() / cnt) ** 0.5  # sqrt inverse frequency: softer than full balancing
    return torch.tensor(w / w.mean(), dtype=torch.float)


@torch.no_grad()
def evaluate(model, vocab, df):
    model.eval()
    preds = {m: [] for m in MECHS}
    for i in range(0, len(df), 128):
        ids, mask = vocab.batch(df.response_post.iloc[i:i + 128].tolist())
        logits, _ = model(ids, mask)
        for m in MECHS:
            preds[m].append(logits[m].argmax(-1).numpy())
    return {m: metrics(df[m], np.concatenate(preds[m])) for m in MECHS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED,
                    help="extra seeds only save test probabilities to results/seeds/ (no model files)")
    args = ap.parse_args()
    set_seed(args.seed)
    tr, va = pd.read_csv(PROC / "train.csv"), pd.read_csv(PROC / "val.csv")
    vocab = Vocab.build(tr.response_post)
    print(f"vocab size {len(vocab.itos)}")
    model = BiLSTMAttn(len(vocab.itos), **ARCH)
    losses = {m: nn.CrossEntropyLoss(weight=class_weights(tr[m].values)) for m in MECHS}
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

    best, best_state, bad = -1, None, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(tr), BS):
            b = tr.iloc[perm[i:i + BS]]
            ids, mask = vocab.batch(b.response_post.tolist())
            logits, _ = model(ids, mask)
            loss = sum(losses[m](logits[m], torch.tensor(b[m].values)) for m in MECHS)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        res = evaluate(model, vocab, va)
        score = np.mean([res[m]["macro_f1"] for m in MECHS])
        print(f"epoch {ep:2d} loss={tot / len(tr):.3f} val meanMacroF1={score:.3f}")
        if score > best:
            best, best_state, best_res, bad = score, {k: v.clone() for k, v in model.state_dict().items()}, res, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stop")
                break

    if args.seed != SEED:
        model.load_state_dict(best_state)
        model.eval()
        te = pd.read_csv(PROC / "test.csv")
        with torch.no_grad():
            probs = {m: [] for m in MECHS}
            for i in range(0, len(te), 128):
                ids, mask = vocab.batch(te.response_post.iloc[i:i + 128].tolist())
                logits, _ = model(ids, mask)
                for m in MECHS:
                    probs[m].append(torch.softmax(logits[m], -1).numpy())
        save_test_probs("bilstm_attn", args.seed, {m: np.concatenate(v) for m, v in probs.items()})
        save_results(f"bilstm_attn_s{args.seed}", "val", best_res)
        raise SystemExit
    out = MODELS / "bilstm_attn"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "config.json").write_text(json.dumps({"arch": ARCH, "itos": vocab.itos}))
    save_results("bilstm_attn", "val", best_res)
