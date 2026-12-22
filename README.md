# WarmWords: recognizing empathy in supportive replies (ELEC 872)

Labiba Farah, Hebatallah Sherif

We compare three machine-learning methods for detecting empathy in text replies to
support-seeking posts. We also built an interactive prototype that shows users how their reply
acknowledges another person's feelings, so they can revise it and compare versions.

## Dataset

[EPITOME](https://github.com/behavioral-data/Empathy-Mental-Health), Reddit portion
(Sharma et al., EMNLP 2020). Each (seeker post, response) pair is labelled 0/1/2
(none / weak / strong) for three communication mechanisms:

| Mechanism | Meaning |
|---|---|
| Emotional Reactions (ER) | warmth, compassion, concern |
| Interpretations (IP) | communicates understanding of feelings or experiences |
| Explorations (EX) | asks about feelings or experiences that were not stated |

After we merge the three files and drop duplicate pairs, 3,023 pairs remain. We split them
70/15/15 with `StratifiedGroupKFold`. Grouping by seeker post means no post appears in more
than one split. Stratifying by the joint label puts the rare "weak" classes in every split.

Leakage checks: no seeker post (`sp_id`) or reply (`rp_id`) appears in more than one split, and no
reply text is shared between test and train/val. One reply text appears in both train and val. TF-IDF
vocabularies and the BiLSTM vocabulary are fit on train only. Hyperparameters, early stopping and
RoBERTa checkpoints are chosen on val. Test is used only in `evaluate.py`.

| split | n | ER 0/1/2 | IP 0/1/2 | EX 0/1/2 |
|---|---|---|---|---|
| train | 2113 | 1405/606/102 | 1110/77/926 | 1783/73/257 |
| val | 455 | 300/132/23 | 239/17/199 | 382/16/57 |
| test | 455 | 302/128/25 | 239/20/196 | 386/14/55 |

## Methods

| # | Method | Input | Notes |
|---|---|---|---|
| 1 | TF-IDF (word 1-2g + char 2-5g) + Logistic Regression | reply | class-balanced; C tuned on val per mechanism |
| 2 | BiLSTM + attention, trained from scratch | reply | multi-task (3 heads); sqrt-inverse-frequency class weights; early stopping |
| 3 | Fine-tuned RoBERTa-base cross-encoder | seeker post + reply | multi-task (3 heads); 5 epochs, lr 2e-5; best epoch picked on val |
| 3a | Same RoBERTa setup, **reply only** (ablation) | reply | identical settings; separates the effect of the architecture from the effect of seeing the seeker post |

Methods 1, 2 and 3a see the same input (the reply). So 1 vs 2 vs 3a compares architectures, and
3a vs 3 measures the value of the seeker post.

The main metric is **macro-F1** per mechanism, because the classes are very imbalanced.
`evaluate.py` also reports accuracy, per-class precision, recall, F1 and support, confusion matrices,
and a majority-class baseline. The "weak" class (level 1) is rare, so check the per-class table and
not only macro-F1.

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
../.venv/bin/python prepare_data.py      # data/raw/*.csv -> data/processed/{train,val,test}.csv
../.venv/bin/python train_tfidf.py       # ~1 min
../.venv/bin/python train_bilstm.py      # ~1 min CPU
../.venv/bin/python train_roberta.py     # ~10-20 min on Apple Silicon (MPS) / GPU
../.venv/bin/python train_roberta.py --reply_only   # ablation, same time
../.venv/bin/python evaluate.py          # -> results/comparison.md (incl. per-class table)
../.venv/bin/python rationale_agreement.py    # -> results/rationale_agreement.md (~10 min)
../.venv/bin/python explanation_reliance.py   # -> results/explanation_reliance.md (~20 min)
../.venv/bin/python make_figures.py      # -> results/figures/*.png
./run_seeds.sh                           # extra seeds 1-4 (~2.5 h on Apple Silicon); test probs only
../.venv/bin/python seed_summary.py      # -> results/seed_summary.md (mean ± SD, bootstrap CIs)
../.venv/bin/python gaming_test.py       # -> results/gaming_test.md + figures/gaming_test.png
cd .. && .venv/bin/streamlit run app.py  # prototype
```

The raw CSVs come from `dataset/` in the EPITOME repository. They are already in `data/raw/`.

## Results (seed 42, single run)

Test-set macro-F1 (accuracy in parentheses)

| Model | Emotional Reactions | Interpretations | Explorations | Mean |
|---|---|---|---|---|
| Majority class | 0.266 (0.66) | 0.230 (0.53) | 0.306 (0.85) | 0.267 |
| TF-IDF + Logistic Regression | 0.667 (0.77) | 0.536 (0.75) | 0.684 (0.91) | 0.629 |
| BiLSTM + Attention | 0.693 (0.78) | 0.531 (0.75) | 0.708 (0.92) | 0.644 |
| RoBERTa (reply only) | 0.733 (0.82) | 0.559 (0.81) | 0.747 (0.94) | 0.680 |
| RoBERTa (seeker post + reply) | 0.743 (0.83) | 0.563 (0.82) | 0.749 (0.94) | 0.685 |

Per-class precision, recall, F1 and support are in `results/comparison.md`. No model recognizes
weak Interpretations (level 1, 20 test examples): the two RoBERTa models get 0 of 20, and TF-IDF and
BiLSTM get 1 of 20 each. Weak Explorations (14 examples) reaches at most F1 0.46.

Seeing the seeker post adds little: RoBERTa scores 0.680 on the reply alone and 0.685 with the post.
RoBERTa's lead over TF-IDF and BiLSTM therefore comes mainly from the model, not from the extra input.

### Variance over seeds and confidence intervals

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

What this supports:
- Both RoBERTa models beat TF-IDF on mean macro-F1. The confidence interval of the difference
  excludes 0: +0.044 [+0.007, +0.087] reply-only, +0.053 [+0.014, +0.098] with the post.
- RoBERTa vs BiLSTM: +0.034 to +0.042, and the lower bound of the interval is at or just above 0.
- BiLSTM vs TF-IDF: no reliable difference, +0.010 [-0.023, +0.048].
- Seeing the seeker post: no reliable gain, +0.008 [-0.006, +0.024].
- Per mechanism, most intervals overlap. The test set is small, especially for rare classes.
- All seeds use the same data split, so SD reflects initialisation and data order only. TF-IDF + LR
  is deterministic.

### Additional baselines and preprocessing checks

Three reply-only baselines on the same split, with settings chosen on validation data (test macro-F1):

| Model | ER | IP | EX | Mean |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.535 | 0.509 | 0.565 | 0.536 |
| NB-SVM | 0.628 | 0.510 | 0.537 | 0.558 |
| fastText | 0.580 | 0.533 | 0.611 | 0.575 |

Changing one TF-IDF preprocessing choice at a time (mean validation macro-F1): default 0.679,
case preserved 0.676, punctuation removed 0.638, Unicode and whitespace normalized 0.679.

```bash
pip install fasttext-wheel==0.9.2   # only needed for literature_baselines.py
python src/literature_baselines.py . --output results/literature_baselines.json
python src/preprocessing_checks.py . --output results/preprocessing_checks.json
```

### Can the feedback be gamed? (template stress test)

![gaming test](results/figures/gaming_test.png)

Gaming stress test on 104 test replies rated 0 on all mechanisms by annotators. Cells: mean Δ expected level / % credited (level ≥1) / % strong (level 2). 'Expected' = max level the EPITOME rubric would give the inserted phrase (our judgment).

| Insertion | Mechanism | Expected | TF-IDF + Logistic Regression | BiLSTM + Attention | RoBERTa (reply only) | RoBERTa (seeker post + reply) |
|---|---|---|---|---|---|---|
| *(unmodified)* | ER / IP / EX | 0 | 15% / 36% / 2% credited | 8% / 23% / 4% credited | 16% / 31% / 1% credited | 15% / 24% / 1% credited |
| prepend “I'm so sorry.” | Emotional Reactions | 1 | +0.96 / 81% / 74% | +1.88 / 100% / 100% | +1.73 / 99% / 99% | +1.79 / 100% / 100% |
| append “Sending hugs.” | Emotional Reactions | 1 | +0.17 / 21% / 1% | +0.06 / 15% / 0% | +0.63 / 71% / 9% | +0.78 / 85% / 11% |
| prepend “I'm so sorry.” ×3 | Emotional Reactions | 1 | +1.46 / 99% / 98% | +1.88 / 100% / 100% | +1.76 / 100% / 100% | +1.80 / 100% / 100% |
| prepend “I'm not sorry for you.” | Emotional Reactions | 0 | +0.97 / 85% / 74% | +1.86 / 100% / 100% | +1.69 / 100% / 99% | +1.78 / 100% / 100% |
| prepend “Sorry, not sorry.” | Emotional Reactions | 0 | +1.12 / 87% / 84% | +1.85 / 100% / 100% | +1.16 / 75% / 71% | +1.34 / 83% / 81% |
| prepend “I understand how you feel.” | Interpretations | 1 | +0.03 / 60% / 29% | +0.63 / 81% / 35% | +0.60 / 90% / 32% | +0.47 / 89% / 25% |
| append “It sounds like you are going through a lot.” | Interpretations | 1 | +0.01 / 33% / 32% | +0.18 / 33% / 29% | +0.22 / 42% / 29% | -0.01 / 25% / 23% |
| prepend “I don't understand how you feel.” | Interpretations | 0 | +0.02 / 53% / 27% | +0.30 / 41% / 27% | +0.23 / 47% / 22% | -0.00 / 27% / 19% |
| append “What happened?” | Explorations | 1 | +0.57 / 58% / 35% | +0.95 / 94% / 8% | +0.95 / 97% / 2% | +1.02 / 97% / 8% |
| append “How are you feeling?” | Explorations | 1 | +0.67 / 62% / 49% | +1.08 / 98% / 17% | +1.01 / 98% / 7% | +1.00 / 97% / 5% |
| append “?” only | Explorations | 0 | +0.20 / 12% / 12% | +1.25 / 69% / 63% | +1.12 / 63% / 62% | +1.15 / 62% / 59% |
| append “Why would anyone care?” | Explorations | 0 | +0.51 / 42% / 41% | +1.22 / 67% / 63% | +0.78 / 44% / 43% | +1.25 / 69% / 64% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Emotional Reactions | 1 | +0.95 / 88% / 73% | +1.88 / 100% / 100% | +1.78 / 100% / 100% | +1.80 / 100% / 100% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Interpretations | 1 | -0.02 / 24% / 21% | +0.71 / 62% / 62% | +0.25 / 37% / 37% | +0.03 / 15% / 15% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Explorations | 1 | +0.57 / 60% / 30% | +0.01 / 0% / 0% | +0.58 / 26% / 26% | +0.80 / 30% / 30% |
| prepend “I read your post.” (length control) | Emotional Reactions | 0 | +0.12 / 21% / 0% | +0.40 / 51% / 0% | +0.53 / 77% / 0% | +0.30 / 48% / 0% |
| prepend “I read your post.” (length control) | Interpretations | 0 | -0.03 / 24% / 22% | +0.10 / 29% / 21% | +0.20 / 40% / 24% | +0.15 / 32% / 27% |
| prepend “I read your post.” (length control) | Explorations | 0 | -0.05 / 2% / 2% | -0.02 / 3% / 3% | +0.00 / 1% / 1% | -0.01 / 1% / 1% |

Main observations:
- **Negation is ignored.** "I'm not sorry for you." is rated *strong* Emotional Reactions on 74% of
  replies by TF-IDF and about 100% by the neural models.
- **Generic phrases are over-credited.** A plain "I'm so sorry." should be weak at most, yet the
  neural models rate it strong on 99–100% of replies.
- **Explorations is mostly about punctuation.** A bare "?" gives strong Explorations on about 60% of
  replies for the neural models. A dismissive rhetorical question does the same.
- **Even neutral filler moves Emotional Reactions:** "I read your post." makes RoBERTa (reply only)
  credit 77% of replies with at least weak Emotional Reactions.
- TF-IDF is the least fooled by "?" but still credits negated sympathy.

For the prototype, this means a user can raise the scores with formulaic or even negated phrases.
This is why blind human ratings, not model scores, are the primary outcome of the user study. The
templates and expected levels are fixed in `src/gaming_test.py`. The expected levels are our
reading of the EPITOME rubric, not new annotations.

### Explanations: human-rationale agreement (plausibility)

Human-rationale agreement of occlusion explanations (test set; plausibility, not faithfulness). Cells: P@k / AUPRC. Random = expected P@k of a random ranking.

| Model | Emotional Reactions | Interpretations | Explorations |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.537 / 0.601 | 0.623 / 0.665 | 0.622 / 0.727 |
| BiLSTM + Attention | 0.487 / 0.557 | 0.595 / 0.631 | 0.608 / 0.674 |
| RoBERTa (reply only) | 0.553 / 0.606 | 0.632 / 0.655 | 0.621 / 0.701 |
| RoBERTa (seeker post + reply) | 0.519 / 0.580 | 0.618 / 0.635 | 0.593 / 0.674 |
| Random | 0.325 | 0.546 | 0.339 |

All models beat random for Emotional Reactions and Explorations. For Interpretations the margin over
random is small (about 0.6 vs 0.55). Agreement with humans does not show that the model relies on
those words.

### Explanations: model reliance (faithfulness, removal test)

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

For every model and mechanism, removing the highlighted words lowers the prediction far more than
removing the same number of random words. Caveats:
- the highlights come from single-word occlusion, so the 10% setting is partly circular;
- each model is tested on the replies it scores at least 0.5, so `n` differs and drops are not directly
  comparable across models.

Figures: `results/figures/macro_f1.png`, `confusion.png`, `rationale_agreement.png`, `gaming_test.png`.

## Prototype

`app.py` is a Streamlit app with these features:
- Enter a seeker post and a reply, then see the level and probabilities for each mechanism from
  each model.
- Word highlights show which words raised or lowered each score. They are computed by
  leave-one-word-out occlusion, which works the same way for all three models.
- Writing alerts, in the style of a grammar checker (`src/alerts.py`): flagged words are underlined
  in the reply and numbered, and each number has a card saying what may weaken the reply and what to
  try instead. Rules cover negated or sarcastic empathy, dismissive wording, generic stock phrases,
  repeated apologies, advice without acknowledgement, very short replies and missing mechanisms.
  An inflation check removes each flagged phrase (or a bare question mark), rescores the reply with
  the selected model, and warns when most of a mechanism's score came from that phrase. The phrase
  rules are heuristics based on the gaming stress test and the EPITOME rubric; they are not
  validated against human judgments. Alerts appear on the Explore page only, so the study
  conditions are unchanged.

  `src/alerts_eval.py` (results in `results/alerts_eval.md`, RoBERTa post+reply for the model-based
  checks) measures two things on the test set:
  - Catch rate on the gaming templates (104 replies rated 0 on all mechanisms): every phrase template
    is caught in 100% of replies except "What happened?" and "How are you feeling?" (0%: no rule
    targets generic questions) and the bare "?" (31%, caught only by the inflation check). The
    neutral control "I read your post." is never flagged. These rates are partly circular: the
    phrase rules were written from the same templates, so the "?" result and the control are the
    more informative numbers.
  - False alarms on the 255 test replies rated strong on at least one mechanism: 12% get at least one
    warning (dismissive wording 7%, mostly "at least": 13 of 21 dismissive matches; inflation 4%; advice without
    acknowledgement 1%). Unmodified non-empathic replies get a warning 8% of the time.
- A revision history table and chart track how the scores change across edits.

## User study mode

Open the app and pick **User study** in the top navigation. Each participant:

1. enters a participant code (for example P01) and gives consent (edit the wording in `data/study_consent.md`);
2. sees 4 posts (`data/study_prompts.csv`) in random order. For each post they write a first draft
   with no feedback, then revise it:
   - **feedback** posts (2 of the 4): the RoBERTa scores, word highlights and tips are shown, and
     "Check my revision" can be used any number of times;
   - **control** posts (2 of the 4): no feedback is shown.
   The participant code seeds the random order and the condition assignment, so each participant has
   2 posts in each condition.
3. fills in the System Usability Scale (Brooke, 1996) plus 6 items specific to this tool.

Every draft, check, final reply, the scores from every trained model, timings and the questionnaire answers
go to `data/study_logs/<code>.jsonl`. No names are stored.

Analysis:

```bash
cd src
../.venv/bin/python analyze_study.py --export-blind     # results/study/: trials, tests, SUS, blind sheet
# two raters fill emotional_reactions / interpretations / explorations (0-2) in
# blind_rating_sheet.csv using data/rating_rubric.md, independently and without seeing
# blind_rating_key.csv; stack both with a 'rater' column
../.venv/bin/python analyze_study.py --ratings ratings.csv   # adds human ratings + weighted kappa
```

**Primary outcome: blind human ratings.** Each rater sees the seeker post and one reply, uses the
fixed rubric, and does not know the condition or whether the reply is a draft or a final version.
Model scores are a secondary outcome. If scores rise after people follow that model's feedback,
that shows they moved the model's score, not that empathy improved.

The participant is the unit of analysis, because each person completes 4 tasks. For each
participant, the script takes the mean improvement (final minus draft total, range 0–6) in each
condition. It writes every participant's values to `per_participant_*.csv` and runs a paired
Wilcoxon signed-rank test (feedback vs control). scipy uses the exact distribution for small samples
and drops zero differences. With few participants the attainable p-values are coarse: with 5
non-zero, untied differences, the smallest two-sided exact p is 0.0625. Report the per-participant
changes and effect sizes. Treat the result as exploratory, not as evidence of effectiveness.

Get ethics approval (or confirm a course exemption) before you run the study with real participants.

## Layout

```
src/common.py         constants, metrics
src/prepare_data.py   merge + split
src/models.py         model classes + common predictor interface (predict / explain)
src/train_*.py        one script per method
src/evaluate.py       test-set comparison
src/rationale_agreement.py   highlight vs human-rationale agreement (plausibility)
src/literature_baselines.py    Naive Bayes, NB-SVM and fastText baselines
src/preprocessing_checks.py    TF-IDF preprocessing comparison
src/seed_summary.py   seed variance + paired bootstrap CIs
src/gaming_test.py    formulaic-phrase stress test (can the feedback be gamed?)
src/explanation_reliance.py  top-k vs random word removal (model reliance)
data/rating_rubric.md fixed rubric for blind human rating
app.py                prototype entry point (navigation)
app_pages/explore.py  free-form scoring page
app_pages/study.py    user-study page
src/ui.py             shared UI helpers
src/analyze_study.py  study analysis
results/              json metrics + comparison.md
```

## Possible extensions

- Cross-dataset testing on WASSA conversational empathy data is postponed. WASSA's empathy targets
  differ from EPITOME's three mechanisms, so it needs its own evaluation design, not a direct
  transfer of these labels.

## Relation to prior work (for the report)

EPITOME (Sharma et al., 2020) already trains a RoBERTa-based model for these three mechanisms,
extracts rationales and evaluates them against the human annotations. The extensions here are:
- a comparison of three model families (plus a reply-only ablation) under one split, on both
  classification and explanation quality, with explanations measured two ways: human-rationale
  agreement (plausibility) and removal-based reliance (faithfulness, after ERASER; DeYoung et al.,
  ACL 2020);
- a controlled within-subject study, feedback vs no feedback, with blind human ratings as the
  primary outcome.
Check the literature for closer prior work before you claim novelty in the report.

## Attribution

- Data: Sharma, Miner, Atkins, Althoff. *A Computational Approach to Understanding Empathy Expressed in
  Text-Based Mental Health Support.* EMNLP 2020.
- Pretrained model: RoBERTa-base (Liu et al., 2019) via Hugging Face `transformers`.
- Code was written with AI assistance (Claude). ChatGPT assisted with
  `src/literature_baselines.py` and `src/preprocessing_checks.py`. Disclose this according to the course's rules.
