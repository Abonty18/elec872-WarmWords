"""User-study page.

Within-subject design. Each participant gets the 4 posts in data/study_prompts.csv in random order.
For every post they write a first draft (no feedback), then revise it.
  - feedback condition: during revision they see the model's scores, word highlights and tips
  - control condition : they revise with no feedback
Two posts per condition, assignment randomized (seeded by participant code) so it is balanced.

Everything is appended to data/study_logs/<participant>.jsonl. Analyse with src/analyze_study.py.
"""
import json
import random
import re
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from common import ROOT
from models import DISPLAY
from ui import load_models, score, expected, render_levels, render_explanations

PROMPTS_FILE = ROOT / "data" / "study_prompts.csv"
CONSENT_FILE = ROOT / "data" / "study_consent.md"
LOG_DIR = ROOT / "data" / "study_logs"
FEEDBACK_MODEL = "roberta"  # the model whose feedback participants see
PID_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")

# System Usability Scale (Brooke, 1996). "system" = the feedback tool.
SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]
CUSTOM_ITEMS = {
    "useful": "The feedback helped me improve my replies.",
    "trust_scores": "The scores matched my own sense of how empathetic my reply was.",
    "trust_highlights": "The highlighted words made sense to me.",
    "understand": "I understood what Emotional Reactions, Interpretations and Explorations meant.",
    "judged": "I felt judged by the tool.",
    "use_again": "I would use a tool like this when replying to someone in distress.",
}
LIKERT = [1, 2, 3, 4, 5]


def sus_score(answers):
    """Standard SUS scoring: odd items (1-based) contribute x-1, even items 5-x; sum x 2.5 -> 0..100."""
    return 2.5 * sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers))


def make_plan(pid, prompt_ids):
    rng = random.Random(f"empathy-study-{pid}")
    order = prompt_ids[:]
    rng.shuffle(order)
    conds = ["feedback", "control"] * (len(order) // 2) + ["feedback"] * (len(order) % 2)
    rng.shuffle(conds)
    return [{"prompt_id": p, "condition": c} for p, c in zip(order, conds)]


def log(event, **data):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "pid": st.session_state.study_pid, "event": event, **data}
    with open(LOG_DIR / f"{st.session_state.study_pid}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def reset_study():
    for k in [k for k in st.session_state if k.startswith("study_")]:
        del st.session_state[k]


@st.cache_data
def load_prompts():
    return pd.read_csv(PROMPTS_FILE).set_index("prompt_id")


models = load_models()
if FEEDBACK_MODEL not in models:
    st.error(f"The feedback model '{FEEDBACK_MODEL}' is not trained. Train it first (see README).")
    st.stop()
prompts = load_prompts()

if "study_stage" not in st.session_state:
    st.session_state.study_stage = "setup"
stage = st.session_state.study_stage

st.title("WarmWords: user study")

# ------------------------------------------------------------------ setup
if stage == "setup":
    st.markdown(CONSENT_FILE.read_text())
    pid = st.text_input("Participant code (assigned by the facilitator, e.g. P01)", max_chars=20)
    consent = st.checkbox("I have read the information above and agree to take part.")
    valid = bool(PID_RE.match(pid))
    exists = valid and (LOG_DIR / f"{pid}.jsonl").exists()
    if pid and not valid:
        st.warning("Use letters, digits, - or _ only.")
    if exists:
        st.warning("This participant code already has a log. Use a new code.")
    if st.button("Start", type="primary", disabled=not (valid and consent and not exists)):
        st.session_state.study_pid = pid
        st.session_state.study_plan = make_plan(pid, list(prompts.index))
        st.session_state.study_i = 0
        st.session_state.study_t0 = time.time()
        log("start", plan=st.session_state.study_plan, feedback_model=FEEDBACK_MODEL)
        st.session_state.study_stage = "draft"
        st.rerun()

# ------------------------------------------------------------------ draft / revise
elif stage in ("draft", "revise"):
    plan = st.session_state.study_plan
    i = st.session_state.study_i
    item = plan[i]
    seeker = prompts.loc[item["prompt_id"], "seeker_post"]
    st.progress(i / len(plan), text=f"Post {i + 1} of {len(plan)}")
    with st.container(border=True):
        st.caption("Someone posted this, asking for support:")
        st.markdown(f"> {seeker}")

    if stage == "draft":
        st.markdown("Write a reply to this person as you normally would.")
        draft = st.text_area("Your reply", key=f"study_draft_{i}", height=150)
        if st.button("Submit first draft", type="primary", disabled=not draft.strip()):
            sc = score(models, seeker, draft)
            log("draft", prompt_id=item["prompt_id"], condition=item["condition"], text=draft,
                scores=expected(sc), seconds=round(time.time() - st.session_state.study_t0, 1))
            st.session_state[f"study_final_{i}"] = draft
            st.session_state.study_checks = 0
            st.session_state.study_t0 = time.time()
            if item["condition"] == "feedback":
                st.session_state.study_fb = {
                    "text": draft, "scores": {FEEDBACK_MODEL: sc[FEEDBACK_MODEL]},
                    "explain": models[FEEDBACK_MODEL].explain(seeker, draft)}
            st.session_state.study_stage = "revise"
            st.rerun()

    else:  # revise
        if item["condition"] == "feedback":
            st.markdown("Here is automated feedback on your reply. Revise it if you think you can improve it. "
                        "Use **Check my revision** as often as you like.")
        else:
            st.markdown("Read your reply again and revise it if you think you can improve it. "
                        "No automated feedback is shown for this post.")
        final = st.text_area("Your reply (edit it here)", key=f"study_final_{i}", height=150)
        row = st.container(horizontal=True)
        check = item["condition"] == "feedback" and row.button("Check my revision", disabled=not final.strip())
        submit = row.button("Submit final reply", type="primary", disabled=not final.strip())

        if check:
            sc = score(models, seeker, final)
            st.session_state.study_checks += 1
            st.session_state.study_fb = {"text": final, "scores": {FEEDBACK_MODEL: sc[FEEDBACK_MODEL]},
                                         "explain": models[FEEDBACK_MODEL].explain(seeker, final)}
            log("check", prompt_id=item["prompt_id"], condition=item["condition"], text=final,
                scores=expected(sc), seconds=round(time.time() - st.session_state.study_t0, 1))

        if submit:
            sc = score(models, seeker, final)
            log("final", prompt_id=item["prompt_id"], condition=item["condition"], text=final,
                scores=expected(sc), seconds=round(time.time() - st.session_state.study_t0, 1),
                n_checks=st.session_state.study_checks)
            st.session_state.pop("study_fb", None)
            st.session_state.study_i += 1
            st.session_state.study_t0 = time.time()
            st.session_state.study_stage = "questionnaire" if st.session_state.study_i >= len(plan) else "draft"
            st.rerun()

        fb = st.session_state.get("study_fb")
        if item["condition"] == "feedback" and fb:
            st.divider()
            st.subheader("Feedback")
            if fb["text"] != final:
                st.caption("This feedback is for an earlier version. Click **Check my revision** to update it.")
            render_levels(fb["scores"], show_tips_for=FEEDBACK_MODEL)
            st.subheader("Which words mattered?")
            render_explanations(fb["explain"])
            st.caption(f"Model: {DISPLAY[FEEDBACK_MODEL]}. Levels: none / weak / strong.")

# ------------------------------------------------------------------ questionnaire
elif stage == "questionnaire":
    st.markdown("Almost done. Please rate each statement about the **feedback tool** "
                "(1 = strongly disagree, 5 = strongly agree).")
    with st.form("study_questionnaire"):
        sus = [st.segmented_control(f"{n + 1}. {q}", LIKERT, key=f"study_sus_{n}")
               for n, q in enumerate(SUS_ITEMS)]
        st.divider()
        custom = {k: st.segmented_control(q, LIKERT, key=f"study_c_{k}") for k, q in CUSTOM_ITEMS.items()}
        comment = st.text_area("Any other comments about the tool? (optional)")
        sent = st.form_submit_button("Submit questionnaire", type="primary")
    if sent:
        if any(a is None for a in sus) or any(v is None for v in custom.values()):
            st.error("Please answer every statement before submitting.")
        else:
            log("questionnaire", sus_items=sus, sus_score=sus_score(sus), custom=custom, comment=comment)
            st.session_state.study_stage = "done"
            st.rerun()

# ------------------------------------------------------------------ done
else:
    st.success("Thank you for taking part. Please let the facilitator know you have finished.",
               title="Session complete")
    if st.button("Start a new participant (facilitator)"):
        reset_study()
        st.rerun()
