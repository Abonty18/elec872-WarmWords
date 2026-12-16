Test-set macro-F1 (accuracy in parentheses)

| Model | Emotional Reactions | Interpretations | Explorations | Mean |
|---|---|---|---|---|
| Majority class | 0.266 (0.66) | 0.230 (0.53) | 0.306 (0.85) | 0.267 |
| TF-IDF + Logistic Regression | 0.667 (0.77) | 0.536 (0.75) | 0.684 (0.91) | 0.629 |
| BiLSTM + Attention | 0.693 (0.78) | 0.531 (0.75) | 0.708 (0.92) | 0.644 |
| RoBERTa (reply only) | 0.733 (0.82) | 0.559 (0.81) | 0.747 (0.94) | 0.680 |
| RoBERTa (seeker post + reply) | 0.743 (0.83) | 0.563 (0.82) | 0.749 (0.94) | 0.685 |

Per-class precision / recall / F1 on the test set (support = number of test examples)

**Emotional Reactions**

| Model | Level | Support | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0 | 302 | 0.84 | 0.86 | 0.85 |
| TF-IDF + Logistic Regression | 1 | 128 | 0.61 | 0.60 | 0.61 |
| TF-IDF + Logistic Regression | 2 | 25 | 0.63 | 0.48 | 0.55 |
| BiLSTM + Attention | 0 | 302 | 0.80 | 0.90 | 0.85 |
| BiLSTM + Attention | 1 | 128 | 0.67 | 0.53 | 0.59 |
| BiLSTM + Attention | 2 | 25 | 0.81 | 0.52 | 0.63 |
| RoBERTa (reply only) | 0 | 302 | 0.93 | 0.86 | 0.89 |
| RoBERTa (reply only) | 1 | 128 | 0.65 | 0.77 | 0.71 |
| RoBERTa (reply only) | 2 | 25 | 0.60 | 0.60 | 0.60 |
| RoBERTa (seeker post + reply) | 0 | 302 | 0.92 | 0.88 | 0.90 |
| RoBERTa (seeker post + reply) | 1 | 128 | 0.68 | 0.75 | 0.71 |
| RoBERTa (seeker post + reply) | 2 | 25 | 0.59 | 0.64 | 0.62 |

**Interpretations**

| Model | Level | Support | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0 | 239 | 0.80 | 0.77 | 0.78 |
| TF-IDF + Logistic Regression | 1 | 20 | 0.14 | 0.05 | 0.07 |
| TF-IDF + Logistic Regression | 2 | 196 | 0.72 | 0.80 | 0.75 |
| BiLSTM + Attention | 0 | 239 | 0.77 | 0.84 | 0.80 |
| BiLSTM + Attention | 1 | 20 | 0.06 | 0.05 | 0.05 |
| BiLSTM + Attention | 2 | 196 | 0.78 | 0.70 | 0.74 |
| RoBERTa (reply only) | 0 | 239 | 0.89 | 0.81 | 0.84 |
| RoBERTa (reply only) | 1 | 20 | 0.00 | 0.00 | 0.00 |
| RoBERTa (reply only) | 2 | 196 | 0.77 | 0.90 | 0.83 |
| RoBERTa (seeker post + reply) | 0 | 239 | 0.87 | 0.85 | 0.86 |
| RoBERTa (seeker post + reply) | 1 | 20 | 0.00 | 0.00 | 0.00 |
| RoBERTa (seeker post + reply) | 2 | 196 | 0.79 | 0.87 | 0.83 |

**Explorations**

| Model | Level | Support | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0 | 386 | 0.94 | 0.98 | 0.96 |
| TF-IDF + Logistic Regression | 1 | 14 | 0.56 | 0.36 | 0.43 |
| TF-IDF + Logistic Regression | 2 | 55 | 0.73 | 0.60 | 0.66 |
| BiLSTM + Attention | 0 | 386 | 0.97 | 0.96 | 0.96 |
| BiLSTM + Attention | 1 | 14 | 0.50 | 0.36 | 0.42 |
| BiLSTM + Attention | 2 | 55 | 0.70 | 0.80 | 0.75 |
| RoBERTa (reply only) | 0 | 386 | 1.00 | 0.97 | 0.98 |
| RoBERTa (reply only) | 1 | 14 | 0.41 | 0.50 | 0.45 |
| RoBERTa (reply only) | 2 | 55 | 0.75 | 0.87 | 0.81 |
| RoBERTa (seeker post + reply) | 0 | 386 | 1.00 | 0.97 | 0.98 |
| RoBERTa (seeker post + reply) | 1 | 14 | 0.38 | 0.57 | 0.46 |
| RoBERTa (seeker post + reply) | 2 | 55 | 0.78 | 0.84 | 0.81 |

