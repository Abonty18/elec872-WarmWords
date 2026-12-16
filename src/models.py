"""Model definitions + a common predictor interface used by evaluation and the app.

Every predictor exposes:
    predict(seekers: list[str], responses: list[str]) -> {mech: np.ndarray (n, 3) of probabilities}
    explain(seeker: str, response: str) -> {mech: list[(word, score)]}
        score > 0 means the word pushes the prediction toward *more* empathy.
"""
import re
import json
import numpy as np
import torch
import torch.nn as nn
import joblib

from common import MECHS, MODELS, device

TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def expected_level(probs):
    """Probability-weighted level in [0, 2]: a smooth score for the UI."""
    return probs @ np.array([0.0, 1.0, 2.0])


def _occlusion(predict_fn, seeker, response, n_words_max=120):
    """Model-agnostic word importance: drop each word, measure the change in expected level."""
    words = response.split()[:n_words_max]
    base = {m: expected_level(p)[0] for m, p in predict_fn([seeker], [" ".join(words)]).items()}
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    if not variants:
        return {m: [] for m in MECHS}
    out = predict_fn([seeker] * len(variants), variants)
    return {m: [(w, float(base[m] - expected_level(out[m])[i])) for i, w in enumerate(words)] for m in MECHS}


# ---------------------------------------------------------------- 1. TF-IDF + Logistic Regression
class TfidfPredictor:
    name = "tfidf_lr"

    def __init__(self, path=MODELS / "tfidf_lr.joblib"):
        self.pipes = joblib.load(path)  # {mech: sklearn Pipeline}

    def predict(self, seekers, responses):
        return {m: self.pipes[m].predict_proba(list(responses)) for m in MECHS}

    def explain(self, seeker, response):
        return _occlusion(self.predict, seeker, response)


# ---------------------------------------------------------------- 2. BiLSTM + attention (from scratch)
class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, emb=200, hidden=128, dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({m: nn.Linear(2 * hidden, 3) for m in MECHS})

    def forward(self, ids, mask):
        h, _ = self.lstm(self.drop(self.emb(ids)))
        scores = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=-1)
        ctx = self.drop((alpha.unsqueeze(-1) * h).sum(1))
        return {m: self.heads[m](ctx) for m in MECHS}, alpha


class Vocab:
    def __init__(self, itos):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq=2):
        from collections import Counter
        c = Counter(t for x in texts for t in tokenize(x))
        return cls(["<pad>", "<unk>"] + sorted(w for w, n in c.items() if n >= min_freq))

    def encode(self, text, max_len=200):
        return [self.stoi.get(t, 1) for t in tokenize(text)[:max_len]] or [1]

    def batch(self, texts, max_len=200):
        seqs = [self.encode(t, max_len) for t in texts]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        return ids, ids != 0


class BiLSTMPredictor:
    name = "bilstm_attn"

    def __init__(self, path=MODELS / "bilstm_attn"):
        cfg = json.loads((path / "config.json").read_text())
        self.vocab = Vocab(cfg["itos"])
        self.model = BiLSTMAttn(len(self.vocab.itos), **cfg["arch"])
        self.model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def predict(self, seekers, responses, bs=64):
        out = {m: [] for m in MECHS}
        responses = list(responses)
        for i in range(0, len(responses), bs):
            ids, mask = self.vocab.batch(responses[i:i + bs])
            logits, _ = self.model(ids, mask)
            for m in MECHS:
                out[m].append(torch.softmax(logits[m], -1).numpy())
        return {m: np.concatenate(v) for m, v in out.items()}

    def explain(self, seeker, response):
        return _occlusion(self.predict, seeker, response)


# ---------------------------------------------------------------- 3. Fine-tuned RoBERTa cross-encoder
class MultiHeadTransformer(nn.Module):
    """Encodes (seeker post, response) jointly; one 3-way head per mechanism."""

    def __init__(self, base_name, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(base_name)
        hid = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({m: nn.Linear(hid, 3) for m in MECHS})

    def forward(self, **enc):
        cls = self.drop(self.enc(**enc).last_hidden_state[:, 0])
        return {m: self.heads[m](cls) for m in MECHS}


def encode(tok, seekers, responses, max_len, reply_only=False):
    """Tokenize (seeker, reply) pairs, or the reply alone for the reply-only ablation."""
    if reply_only:
        return tok(list(responses), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    return tok(list(seekers), list(responses), truncation="longest_first", max_length=max_len,
               padding=True, return_tensors="pt")


class TransformerPredictor:
    name = "roberta"

    def __init__(self, path=MODELS / "roberta"):
        from transformers import AutoTokenizer
        cfg = json.loads((path / "config.json").read_text())
        self.max_len = cfg["max_len"]
        self.reply_only = cfg.get("reply_only", False)
        self.tok = AutoTokenizer.from_pretrained(path / "tokenizer")
        self.model = MultiHeadTransformer(cfg["base"])
        self.model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        self.dev = device()
        self.model.to(self.dev).eval()

    @torch.no_grad()
    def predict(self, seekers, responses, bs=32):
        out = {m: [] for m in MECHS}
        seekers, responses = list(seekers), list(responses)
        for i in range(0, len(responses), bs):
            enc = encode(self.tok, seekers[i:i + bs], responses[i:i + bs], self.max_len,
                         self.reply_only).to(self.dev)
            logits = self.model(**enc)
            for m in MECHS:
                out[m].append(torch.softmax(logits[m].float(), -1).cpu().numpy())
        return {m: np.concatenate(v) for m, v in out.items()}

    def explain(self, seeker, response):
        return _occlusion(self.predict, seeker, response)


class TransformerReplyOnlyPredictor(TransformerPredictor):
    """Ablation: same RoBERTa setup but sees only the reply, like methods 1-2."""
    name = "roberta_reply"

    def __init__(self, path=MODELS / "roberta_reply"):
        super().__init__(path)


PREDICTORS = {"tfidf_lr": TfidfPredictor, "bilstm_attn": BiLSTMPredictor,
              "roberta_reply": TransformerReplyOnlyPredictor, "roberta": TransformerPredictor}
DISPLAY = {"tfidf_lr": "TF-IDF + Logistic Regression", "bilstm_attn": "BiLSTM + Attention",
           "roberta_reply": "RoBERTa (reply only)", "roberta": "RoBERTa (seeker post + reply)"}
