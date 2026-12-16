Test macro-F1 over seeds (mean ± SD across seeds; [95% bootstrap CI of the seed-averaged score, 2000 resamples]). Seeds per model in parentheses.

| Model | Emotional Reactions | Interpretations | Explorations | Mean |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (1) | 0.667 ± 0.000 [0.589, 0.734] | 0.536 ± 0.000 [0.492, 0.590] | 0.684 ± 0.000 [0.579, 0.773] | 0.629 ± 0.000 [0.584, 0.667] |
| BiLSTM + Attention (5) | 0.692 ± 0.016 [0.627, 0.747] | 0.534 ± 0.012 [0.504, 0.566] | 0.692 ± 0.026 [0.611, 0.759] | 0.639 ± 0.014 [0.603, 0.668] |
| RoBERTa (reply only) (5) | 0.738 ± 0.010 [0.673, 0.791] | 0.561 ± 0.005 [0.541, 0.580] | 0.722 ± 0.017 [0.653, 0.785] | 0.673 ± 0.008 [0.641, 0.702] |
| RoBERTa (seeker post + reply) (5) | 0.748 ± 0.003 [0.683, 0.800] | 0.562 ± 0.003 [0.541, 0.580] | 0.736 ± 0.018 [0.662, 0.808] | 0.682 ± 0.005 [0.646, 0.713] |

Paired bootstrap of differences in seed-averaged macro-F1 (row model minus column model): mean difference [95% CI], and % of resamples where the row model is better.

| Comparison | Emotional Reactions | Interpretations | Explorations | Mean |
|---|---|---|---|---|
| BiLSTM + Attention − TF-IDF + Logistic Regression | +0.025 [-0.031, +0.080] (82%) | -0.002 [-0.033, +0.026] (49%) | +0.008 [-0.081, +0.103] (58%) | +0.010 [-0.023, +0.048] (72%) |
| RoBERTa (reply only) − TF-IDF + Logistic Regression | +0.071 [+0.022, +0.123] (100%) | +0.025 [-0.028, +0.067] (84%) | +0.037 [-0.056, +0.139] (78%) | +0.044 [+0.007, +0.087] (99%) |
| RoBERTa (seeker post + reply) − TF-IDF + Logistic Regression | +0.081 [+0.028, +0.138] (100%) | +0.026 [-0.029, +0.068] (85%) | +0.052 [-0.049, +0.162] (83%) | +0.053 [+0.014, +0.098] (99%) |
| RoBERTa (reply only) − BiLSTM + Attention | +0.046 [+0.000, +0.092] (98%) | +0.027 [-0.005, +0.055] (95%) | +0.029 [-0.053, +0.113] (76%) | +0.034 [+0.000, +0.068] (98%) |
| RoBERTa (seeker post + reply) − BiLSTM + Attention | +0.056 [+0.008, +0.107] (99%) | +0.028 [-0.004, +0.056] (96%) | +0.044 [-0.041, +0.128] (85%) | +0.042 [+0.007, +0.077] (99%) |
| RoBERTa (seeker post + reply) − RoBERTa (reply only) | +0.010 [-0.009, +0.031] (84%) | +0.001 [-0.009, +0.010] (58%) | +0.014 [-0.023, +0.055] (76%) | +0.008 [-0.006, +0.024] (87%) |
