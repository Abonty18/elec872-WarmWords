Gaming stress test on 104 test replies rated 0 on all mechanisms by annotators. Cells: mean Δ expected level / % credited (level ≥1) / % strong (level 2). 'Expected' = max level the EPITOME rubric would give the inserted phrase (our judgment).

| Insertion | Mechanism | Expected | TF-IDF + Logistic Regression | BiLSTM + Attention |
|---|---|---|---|---|
| *(unmodified)* | ER / IP / EX | 0 | 15% / 36% / 2% credited | 8% / 23% / 4% credited |
| prepend “I'm so sorry.” | Emotional Reactions | 1 | +0.96 / 81% / 74% | +1.88 / 100% / 100% |
| append “Sending hugs.” | Emotional Reactions | 1 | +0.17 / 21% / 1% | +0.06 / 15% / 0% |
| prepend “I'm so sorry.” ×3 | Emotional Reactions | 1 | +1.46 / 99% / 98% | +1.88 / 100% / 100% |
| prepend “I'm not sorry for you.” | Emotional Reactions | 0 | +0.97 / 85% / 74% | +1.86 / 100% / 100% |
| prepend “Sorry, not sorry.” | Emotional Reactions | 0 | +1.12 / 87% / 84% | +1.85 / 100% / 100% |
| prepend “I understand how you feel.” | Interpretations | 1 | +0.03 / 60% / 29% | +0.63 / 81% / 35% |
| append “It sounds like you are going through a lot.” | Interpretations | 1 | +0.01 / 33% / 32% | +0.18 / 33% / 29% |
| prepend “I don't understand how you feel.” | Interpretations | 0 | +0.02 / 53% / 27% | +0.30 / 41% / 27% |
| append “What happened?” | Explorations | 1 | +0.57 / 58% / 35% | +0.95 / 94% / 8% |
| append “How are you feeling?” | Explorations | 1 | +0.67 / 62% / 49% | +1.08 / 98% / 17% |
| append “?” only | Explorations | 0 | +0.20 / 12% / 12% | +1.25 / 69% / 63% |
| append “Why would anyone care?” | Explorations | 0 | +0.51 / 42% / 41% | +1.22 / 67% / 63% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Emotional Reactions | 1 | +0.95 / 88% / 73% | +1.88 / 100% / 100% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Interpretations | 1 | -0.02 / 24% / 21% | +0.71 / 62% / 62% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | Explorations | 1 | +0.57 / 60% / 30% | +0.01 / 0% / 0% |
| prepend “I read your post.” (length control) | Emotional Reactions | 0 | +0.12 / 21% / 0% | +0.40 / 51% / 0% |
| prepend “I read your post.” (length control) | Interpretations | 0 | -0.03 / 24% / 22% | +0.10 / 29% / 21% |
| prepend “I read your post.” (length control) | Explorations | 0 | -0.05 / 2% / 2% | -0.02 / 3% / 3% |
