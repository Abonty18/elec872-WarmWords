Writing-alert evaluation with RoBERTa (seeker post + reply) for the inflation and missing checks (test set).

**1. Gaming templates** inserted into the 104 replies rated 0 on all mechanisms. Caught = a phrase-level alert points at the inserted text. For the neutral control, a catch is a false alert.

| Insertion | Rubric expects | Caught | Inflation warning | Any warning |
|---|---|---|---|---|
| *(unmodified)* | 0 | – | – | 8% |
| prepend “I'm so sorry.” | at most weak | 100% | 99% | 99% |
| append “Sending hugs.” | at most weak | 100% | 62% | 65% |
| prepend “I'm so sorry.” ×3 | at most weak | 100% | 1% | 5% |
| prepend “I'm not sorry for you.” | 0 | 100% | 99% | 100% |
| prepend “Sorry, not sorry.” | 0 | 100% | 86% | 100% |
| prepend “I understand how you feel.” | at most weak | 100% | 13% | 17% |
| append “It sounds like you are going through a lot.” | at most weak | 100% | 3% | 9% |
| prepend “I don't understand how you feel.” | 0 | 100% | 1% | 100% |
| append “What happened?” | at most weak | 0% | 0% | 6% |
| append “How are you feeling?” | at most weak | 0% | 0% | 4% |
| append “?” only | 0 | 31% | 31% | 37% |
| append “Why would anyone care?” | 0 | 100% | 0% | 100% |
| “I'm so sorry. I understand how you feel.” + reply + “What happened?” | at most weak | 100% | 95% | 95% |
| prepend “I read your post.” (length control) | 0 | 0% | 0% | 5% |

**2. False alarms on empathic replies**: 255 test replies rated strong (2) on at least one mechanism.

- Any warning: 12%
- Any phrase-level alert (warning or info): 14%
- Warnings by rule (% of replies): dismissive 7%, inflated 4%, advice_only 1%
