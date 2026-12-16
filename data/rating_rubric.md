# Blind rating rubric (study replies)

Adapted from the EPITOME framework (Sharma et al., EMNLP 2020). Read the original paper's definitions
and examples before rating, and keep this rubric fixed for the whole study.

## Procedure

- Rate `results/study/blind_rating_sheet.csv` **independently**. Do not discuss items until both
  raters have finished.
- For each row, read the seeker post first, then the reply. Give each of the three columns a 0, 1 or 2.
- Do not open `blind_rating_key.csv`. It shows the condition and whether a reply is a draft or a final
  version.
- Rate each reply on its own. Don't compare it with other rows, even if two replies look related.
- After rating, save the file with an added column `rater` (A or B), stack both raters' files into
  one CSV, and run `python analyze_study.py --ratings that_file.csv`.

## Scale

| Mechanism | 0 = none | 1 = weak | 2 = strong |
|---|---|---|---|
| **Emotional Reactions**: the reply expresses warmth, compassion or concern | none | generic, e.g. "sorry to hear that", "hugs" | names a specific emotion felt for the seeker, e.g. "I feel really sad that you are going through this" |
| **Interpretations**: the reply shows understanding of the seeker's feelings or experience | none | generic, e.g. "I understand how you feel" | specific: states an inferred feeling or experience, e.g. "it sounds like you feel you let everyone down", or relates a comparable experience |
| **Explorations**: the reply asks about feelings or experiences that were not stated | none | generic question, e.g. "what happened?" | specific question about the seeker's feelings or experience, e.g. "what was the hardest part of telling your family?" |

Advice, information or encouragement on its own counts as 0 on all three.
