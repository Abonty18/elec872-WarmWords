Model reliance on highlighted words (test set). Mean drop in expected level (0-2) when the top-k highlighted words vs k random words are removed; k = fraction of reply words. Paired Wilcoxon p over replies.

| Model | Mechanism | n | top / random @10% (p) | top / random @20% (p) | top / random @50% (p) |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | Emotional Reactions | 208 | 0.34 / 0.03 (7e-36) | 0.47 / 0.05 (7e-36) | 0.63 / 0.17 (7e-36) |
| TF-IDF + Logistic Regression | Interpretations | 451 | 0.12 / 0.01 (1e-75) | 0.19 / 0.02 (1e-75) | 0.33 / 0.06 (1e-75) |
| TF-IDF + Logistic Regression | Explorations | 144 | 0.41 / 0.04 (2e-25) | 0.56 / 0.05 (2e-25) | 0.75 / 0.13 (2e-25) |
| BiLSTM + Attention | Emotional Reactions | 119 | 0.62 / 0.06 (3e-21) | 0.78 / 0.17 (3e-21) | 0.91 / 0.45 (2e-19) |
| BiLSTM + Attention | Interpretations | 226 | 0.82 / 0.07 (8e-39) | 1.16 / 0.19 (9e-39) | 1.49 / 0.51 (8e-39) |
| BiLSTM + Attention | Explorations | 76 | 1.36 / 0.15 (5e-14) | 1.43 / 0.28 (6e-14) | 1.53 / 0.83 (2e-13) |
| RoBERTa (reply only) | Emotional Reactions | 177 | 0.57 / 0.08 (1e-30) | 0.65 / 0.16 (1e-30) | 0.80 / 0.43 (1e-24) |
| RoBERTa (reply only) | Interpretations | 264 | 0.64 / 0.07 (5e-45) | 0.81 / 0.14 (7e-45) | 1.06 / 0.47 (2e-42) |
| RoBERTa (reply only) | Explorations | 90 | 0.84 / 0.07 (3e-16) | 1.03 / 0.14 (5e-16) | 1.29 / 0.63 (1e-14) |
| RoBERTa (seeker post + reply) | Emotional Reactions | 169 | 0.57 / 0.06 (2e-29) | 0.65 / 0.12 (3e-29) | 0.76 / 0.36 (9e-26) |
| RoBERTa (seeker post + reply) | Interpretations | 256 | 0.66 / 0.09 (2e-43) | 0.80 / 0.15 (7e-43) | 1.02 / 0.49 (2e-35) |
| RoBERTa (seeker post + reply) | Explorations | 87 | 0.76 / 0.10 (5e-16) | 0.86 / 0.18 (5e-15) | 1.20 / 0.61 (2e-12) |
