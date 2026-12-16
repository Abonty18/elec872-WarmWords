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
