"""Shared Streamlit helpers for the explore and study pages."""
import html
import re

import numpy as np
import streamlit as st

from common import MECHS, MECH_NAMES, LEVELS
from models import PREDICTORS, DISPLAY, expected_level

TIPS = {
    "emotional_reactions": "Name a feeling you have in response: 'I'm really sorry you're dealing with this.'",
    "interpretations": "Reflect what you understood: 'It sounds like you feel stuck because…' or relate a similar experience.",
    "explorations": "Ask a gentle, open question about their feelings: 'What has been the hardest part for you?'",
}


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    loaded = {}
    for key, cls in PREDICTORS.items():
        try:
            loaded[key] = cls()
        except (FileNotFoundError, OSError):
            pass
    return loaded


def score(models, seeker, reply):
    """{model_key: {mech: probs (3,)}} for one reply."""
    return {k: {m: p[m][0] for m in MECHS} for k, p in
            ((k, mdl.predict([seeker], [reply])) for k, mdl in models.items())}


def expected(scores):
    """{model_key: {mech: expected level in [0, 2]}}"""
    return {k: {m: float(expected_level(v[m][None])[0]) for m in MECHS} for k, v in scores.items()}


def highlight(pairs):
    """Words with green (raises score) / red (lowers score) backgrounds; strength = importance."""
    if not pairs:
        return ""
    mx = max(abs(s) for _, s in pairs) or 1.0
    spans = []
    for w, s in pairs:
        a = min(abs(s) / mx, 1.0) * 0.75
        col = f"rgba(34,160,90,{a:.2f})" if s > 0 else f"rgba(220,60,60,{a:.2f})"
        spans.append(f'<span title="{s:+.3f}" style="background:{col};padding:1px 2px;border-radius:3px">'
                     f"{html.escape(w)}</span>")
    return '<div style="line-height:2">' + " ".join(spans) + "</div>"


def top_words(pairs, n=3):
    """Text summary of the highlights, so meaning is not carried by colour alone."""
    pos = [w for w, s in sorted(pairs, key=lambda x: -x[1]) if s > 0.02][:n]
    neg = [w for w, s in sorted(pairs, key=lambda x: x[1]) if s < -0.02][:n]
    parts = []
    if pos:
        parts.append("Raises score: " + ", ".join(f"“{w}”" for w in pos))
    if neg:
        parts.append("Lowers score: " + ", ".join(f"“{w}”" for w in neg))
    return " · ".join(parts) or "No single word stands out."


def render_levels(scores, show_tips_for=None):
    """One column per mechanism: predicted level + probability bar for each model."""
    cols = st.columns(len(MECHS))
    for col, m in zip(cols, MECHS):
        with col:
            st.markdown(f"#### {MECH_NAMES[m]}")
            for k, p in scores.items():
                lvl = int(np.argmax(p[m]))
                st.markdown(f"**{DISPLAY[k]}**: {LEVELS[lvl]} ({lvl})")
                st.progress(float(expected_level(p[m][None])[0]) / 2,
                            text=" · ".join(f"{LEVELS[i]} {p[m][i]:.0%}" for i in range(3)))
            if show_tips_for is not None and int(np.argmax(scores[show_tips_for][m])) < 2:
                st.info(TIPS[m])


UNDERLINE = {"warning": "#c2410c", "info": "#2563eb"}  # underline colour only; numbers carry the meaning
ALERT_ICON = {"warning": ":material/warning:", "info": ":material/lightbulb:"}


def md_escape(text):
    """Escape user text so Markdown in alert bodies shows it literally."""
    return re.sub(r"([\\`*_\[\]<>#$~|])", r"\\\1", str(text))


def underlined(reply, alerts):
    """The reply as HTML with each alert's span underlined and tagged with its alert number(s)."""
    marks = {}  # span -> [(number, severity)]
    for n, al in enumerate(alerts, 1):
        if al.span:
            marks.setdefault(al.span, []).append((n, al.severity))
    pos, parts = 0, []
    for (a, b), tags in sorted(marks.items()):
        if a < pos:  # overlapping span: its card still lists it, but no second underline
            continue
        sev = "warning" if any(s == "warning" for _, s in tags) else "info"
        nums = ",".join(str(n) for n, _ in tags)
        parts.append(html.escape(reply[pos:a]))
        parts.append(f'<span style="text-decoration:underline wavy {UNDERLINE[sev]};text-underline-offset:4px;'
                     f'text-decoration-thickness:2px">{html.escape(reply[a:b])}</span>'
                     f'<sup style="font-weight:600">[{nums}]</sup>')
        pos = b
    parts.append(html.escape(reply[pos:]))
    return '<div style="line-height:2;white-space:pre-wrap">' + "".join(parts) + "</div>"


def render_alerts(reply, alerts):
    """Grammar-checker style: the reply with underlines on the left, one card per alert on the right."""
    n_warn = sum(al.severity == "warning" for al in alerts)
    if not alerts:
        st.success("No issues found. Remember the score is a model's guess, not a human judgment.",
                   icon=":material/check_circle:")
        return
    st.caption(f"{len(alerts)} suggestion{'s' if len(alerts) != 1 else ''}"
               f" ({n_warn} warning{'s' if n_warn != 1 else ''}). Numbers in the reply match the cards. "
               "Rules are heuristics from the gaming test and the EPITOME rubric, not human judgments.")
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown(underlined(reply, alerts), unsafe_allow_html=True)
    with right:
        for n, al in enumerate(alerts, 1):
            body = f"{md_escape(al.message)}\n\n**Try:** {md_escape(al.suggestion)}"
            box = st.warning if al.severity == "warning" else st.info
            box(body, title=f"{n}. {al.title}", icon=ALERT_ICON[al.severity])


def render_explanations(explain):
    st.caption("Green words raise the score for that type of empathy; red words lower it. "
               "Importance = change in score when the word is removed. Hover a word for its value.")
    tabs = st.tabs([MECH_NAMES[m] for m in MECHS])
    for t, m in zip(tabs, MECHS):
        with t:
            st.markdown(highlight(explain[m]), unsafe_allow_html=True)
            st.caption(top_words(explain[m]))
