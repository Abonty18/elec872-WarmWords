"""WarmWords: entry point.

Run:  .venv/bin/streamlit run app.py

Pages
  Explore     free-form scoring, word-level explanations, revision history
  User study  guided session that logs replies with / without feedback (see app_pages/study.py)
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

page = st.navigation([
    st.Page("app_pages/explore.py", title="Explore", icon=":material/edit_note:", default=True,
            help="Score any reply for three types of empathy, see which words drove the score, "
                 "and track your revisions."),
    st.Page("app_pages/study.py", title="User study", icon=":material/science:",
            help="Guided study session: write and revise replies to four posts. "
                 "Every reply and score is logged for analysis."),
], position="top")
page.run()
