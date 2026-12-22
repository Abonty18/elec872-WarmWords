"""Explore page: free-form scoring, explanations and revision history."""
import numpy as np
import pandas as pd
import streamlit as st

from common import MECHS, MECH_NAMES, MECH_HELP, PROC
from models import DISPLAY, expected_level
from alerts import check as check_alerts
from ui import load_models, render_alerts, render_levels, render_explanations


@st.cache_data
def examples():
    try:
        te = pd.read_csv(PROC / "test.csv")
        return te.sample(20, random_state=1)[["seeker_post", "response_post"]].to_dict("records")
    except FileNotFoundError:
        return []


models = load_models()
if not models:
    st.error("No trained models found. Run the training scripts in src/ first (see README).")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
if "seeker" not in st.session_state:
    st.session_state.seeker = ("I've been feeling so alone lately. My friends stopped texting me back "
                               "and I don't know what I did wrong.")
    st.session_state.reply = "Just text them again, it's probably nothing."

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    chosen = st.multiselect("Models to compare", list(models), default=list(models),
                            format_func=lambda k: DISPLAY[k])
    explainer = st.selectbox("Explain with", chosen or list(models), format_func=lambda k: DISPLAY[k],
                             index=len(chosen) - 1 if chosen else 0)
    st.divider()
    st.subheader("EPITOME mechanisms")
    for m in MECHS:
        st.markdown(f"**{MECH_NAMES[m]}**: {MECH_HELP[m]}")
    st.caption("Levels: 0 = none, 1 = weak, 2 = strong. Score = probability-weighted level.")
    ex = examples()
    if ex and st.button("Load a random example from the test set"):
        e = ex[np.random.randint(len(ex))]
        st.session_state.seeker, st.session_state.reply = e["seeker_post"], e["response_post"]
        st.rerun()

# ------------------------------------------------------------------ main
st.title("WarmWords: explore")
st.caption("See how your reply acknowledges another person's feelings, then revise it and watch the "
           "assessment change. Research prototype for ELEC 872, trained on EPITOME Reddit data. "
           "Not a clinical tool.")

c1, c2 = st.columns(2)
seeker = c1.text_area("Post from the person seeking support", key="seeker", height=160)
reply = c2.text_area("Your reply", key="reply", height=160)
go = st.button("Assess reply", type="primary")

if go and reply.strip():
    scores = {}
    for k in chosen:
        probs = models[k].predict([seeker], [reply])
        scores[k] = {m: probs[m][0] for m in MECHS}
    st.session_state.last = {"seeker": seeker, "reply": reply, "scores": scores,
                             "explain": models[explainer].explain(seeker, reply), "explainer": explainer,
                             "alerts": check_alerts(seeker, reply, models[explainer], scores.get(explainer))}
    st.session_state.history.append({
        "version": len(st.session_state.history) + 1, "reply": reply,
        **{f"{DISPLAY[k]} | {MECH_NAMES[m]}": float(expected_level(p[m][None])[0])
           for k, p in scores.items() for m in MECHS},
    })

last = st.session_state.get("last")
if last:
    st.subheader(f"Suggestions ({DISPLAY[last['explainer']]})")
    if last["reply"] != reply:
        st.caption("These suggestions are for an earlier version. Click **Assess reply** to update them.")
    if "alerts" in last:
        render_alerts(last["reply"], last["alerts"])
    st.subheader("Assessment")
    render_levels(last["scores"])
    st.subheader(f"Which words mattered? ({DISPLAY[last['explainer']]})")
    render_explanations(last["explain"])

# ------------------------------------------------------------------ revision history
hist = st.session_state.history
if hist:
    st.subheader("Revision history")
    df = pd.DataFrame(hist).set_index("version")
    score_cols = [c for c in df.columns if c != "reply"]
    if len(df) > 1:
        options = chosen or list(models)
        model_pick = st.selectbox("Plot scores for", options, format_func=lambda k: DISPLAY[k],
                                  index=options.index(explainer) if explainer in options else 0)
        cols = {f"{DISPLAY[model_pick]} | {MECH_NAMES[m]}": MECH_NAMES[m] for m in MECHS}
        plot = df[[c for c in cols if c in df.columns]].rename(columns=cols).dropna(how="all").reset_index()
        plot["version"] = plot["version"].astype(str)  # category axis: whole versions only
        # Fixed 0-2 axis and no zoom, so charts are comparable; marker shapes back up the colours.
        st.echarts_chart({
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
            "grid": {"top": 50, "bottom": 50, "left": 60, "right": 30},
            "dataset": {"source": plot},
            "xAxis": {"type": "category", "name": "Reply version", "nameLocation": "middle", "nameGap": 30},
            "yAxis": {"type": "value", "name": "Score (0–2)", "nameLocation": "middle", "nameGap": 40,
                      "min": 0, "max": 2, "interval": 0.5},
            "series": [{"type": "line", "name": name, "symbol": sym, "symbolSize": 10,
                        "encode": {"x": "version", "y": name}}
                       for name, sym in zip(plot.columns[1:], ["circle", "rect", "triangle"])],
        }, height=350, key="revision_chart", alt="How each empathy score changed across your revisions")
    st.dataframe(df[["reply"] + score_cols].style.format({c: "{:.2f}" for c in score_cols}),
                 width="stretch", alt="Each revision of your reply with its scores")
    if st.button("Clear history"):
        st.session_state.history = []
        st.session_state.pop("last", None)
        st.rerun()
