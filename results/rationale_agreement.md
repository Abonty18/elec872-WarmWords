Human-rationale agreement of occlusion explanations (test set; plausibility, not faithfulness). Cells: P@k / AUPRC. Random = expected P@k of a random ranking.

| Model | Emotional Reactions | Interpretations | Explorations |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.537 / 0.601 | 0.623 / 0.665 | 0.622 / 0.727 |
| BiLSTM + Attention | 0.487 / 0.557 | 0.595 / 0.631 | 0.608 / 0.674 |
| RoBERTa (reply only) | 0.553 / 0.606 | 0.632 / 0.655 | 0.621 / 0.701 |
| RoBERTa (seeker post + reply) | 0.519 / 0.580 | 0.618 / 0.635 | 0.593 / 0.674 |
| Random | 0.325 | 0.546 | 0.339 |
