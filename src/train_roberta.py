"""Method 3: fine-tune RoBERTa as a cross-encoder over (seeker post, response), multi-task (3 heads).
Unlike methods 1-2 it sees the seeker post, so it can judge whether the reply fits what was said.

usage: python train_roberta.py [--base roberta-base] [--epochs 5] [--reply_only]
  --reply_only trains the ablation that sees only the reply (saved to models/roberta_reply), so the
  comparison with methods 1-2 is not confounded by access to the seeker post.
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from common import PROC, MODELS, MECHS, SEED, set_seed, device, metrics, save_results, save_test_probs
from models import MultiHeadTransformer, encode
from train_bilstm import class_weights


@torch.no_grad()
def evaluate(model, tok, df, dev, max_len, reply_only=False, bs=32):
    model.eval()
    preds = {m: [] for m in MECHS}
    for i in range(0, len(df), bs):
        b = df.iloc[i:i + bs]
        enc = encode(tok, b.seeker_post, b.response_post, max_len, reply_only).to(dev)
        logits = model(**enc)
        for m in MECHS:
            preds[m].append(logits[m].argmax(-1).cpu().numpy())
    return {m: metrics(df[m], np.concatenate(preds[m])) for m in MECHS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--reply_only", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="extra seeds keep the best checkpoint in memory and only save test "
                         "probabilities to results/seeds/ (no 500 MB model files)")
    args = ap.parse_args()

    set_seed(args.seed)
    extra_seed = args.seed != SEED
    dev = device()
    print("device:", dev)
    tr, va = pd.read_csv(PROC / "train.csv"), pd.read_csv(PROC / "val.csv")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = MultiHeadTransformer(args.base).to(dev)
    losses = {m: nn.CrossEntropyLoss(weight=class_weights(tr[m].values).to(dev)) for m in MECHS}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, best_res = -1, None
    name = "roberta_reply" if args.reply_only else "roberta"
    out = MODELS / name
    if not extra_seed:
        out.mkdir(parents=True, exist_ok=True)
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(tr), args.bs):
            b = tr.iloc[perm[i:i + args.bs]]
            enc = encode(tok, b.seeker_post, b.response_post, args.max_len, args.reply_only).to(dev)
            logits = model(**enc)
            loss = sum(losses[m](logits[m], torch.tensor(b[m].values, device=dev)) for m in MECHS)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        res = evaluate(model, tok, va, dev, args.max_len, args.reply_only)
        score = np.mean([res[m]["macro_f1"] for m in MECHS])
        print(f"epoch {ep} loss={tot / len(tr):.3f} val meanMacroF1={score:.3f}", flush=True)
        if score > best:
            best, best_res = score, res
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if extra_seed:
                best_state = state
            else:
                torch.save(state, out / "model.pt")

    if extra_seed:
        model.load_state_dict(best_state)
        model.eval()
        te = pd.read_csv(PROC / "test.csv")
        probs = {m: [] for m in MECHS}
        with torch.no_grad():
            for i in range(0, len(te), 32):
                b = te.iloc[i:i + 32]
                logits = model(**encode(tok, b.seeker_post, b.response_post, args.max_len, args.reply_only).to(dev))
                for m in MECHS:
                    probs[m].append(torch.softmax(logits[m].float(), -1).cpu().numpy())
        save_test_probs(name, args.seed, {m: np.concatenate(v) for m, v in probs.items()})
        save_results(f"{name}_s{args.seed}", "val", best_res)
        raise SystemExit

    tok.save_pretrained(out / "tokenizer")
    (out / "config.json").write_text(json.dumps({"base": args.base, "max_len": args.max_len, "reply_only": args.reply_only}))
    save_results(name, "val", best_res)
