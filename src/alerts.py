"""Writing alerts for a supportive reply, in the style of a grammar checker.

Each alert points at a span of the reply (or the whole reply) and says what may weaken it and what
to try instead. Most rules are phrase patterns chosen from the gaming stress test (gaming_test.py)
and the EPITOME rubric: generic stock phrases, negated or sarcastic empathy, dismissive wording,
advice without acknowledgement, very short replies, and missing mechanisms. One rule uses the model
directly: the inflation check removes each flagged phrase (or a bare question mark) and rescores the
reply; if most of a mechanism's score disappears, the score is mostly coming from that phrase.

The rules are heuristics, not a validated classifier. alerts_eval.py measures how often they fire on
the gaming templates and on replies that annotators rated as empathic.

usage: check(seeker, reply, predictor, probs=None) -> list[Alert]
"""
import re
from dataclasses import dataclass, field

import numpy as np

from common import MECHS, MECH_NAMES
from models import expected_level

ER, IP, EX = MECHS

# A mechanism score at or below this counts as "missing"; a drop at least this big after removing a
# phrase counts as "the score mostly comes from that phrase". Both on the 0-2 expected-level scale.
MISSING_BELOW = 0.5
INFLATION_DROP = 0.75
SHORT_WORDS = 8


@dataclass
class Alert:
    rule: str                 # stable rule id, used by alerts_eval.py
    severity: str             # "warning" (may hurt the reply) or "info" (could be stronger)
    title: str
    message: str
    suggestion: str
    span: tuple | None = None  # (start, end) character offsets in the reply; None = whole reply
    mechs: list = field(default_factory=list)


def _rx(*patterns):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


NEGATED = [
    (_rx(r"\bsorry,?\s+not\s+sorry\b"), [ER], "Sarcastic apology",
     "“Sorry, not sorry” reads as sarcasm, not concern.",
     "Say what you are sorry about: “I'm sorry this happened to you.”"),
    (_rx(r"\b(?:i'?m|i am)\s+not\s+(?:\w+\s+)?sorry\b", r"\bnot\s+sorry\s+for\s+you\b"), [ER],
     "Negated apology", "This says the opposite of concern. Models often miss the “not” and still score it high.",
     "Remove it, or say what you feel: “I'm really sorry you're going through this.”"),
    (_rx(r"\b(?:i\s+)?(?:don'?t|do\s+not|can'?t|cannot)\s+(?:really\s+)?understand\s+(?:how|why|what)\s+you\b"),
     [IP], "Negated understanding", "Saying you don't understand can push the person away.",
     "Reflect what you did understand: “It sounds like you feel…”"),
]

DISMISSIVE = _rx(
    r"\bat\s+least\b", r"\bcalm\s+down\b", r"\bget\s+over\s+it\b", r"\bmove\s+on\b",
    r"\b(?:it\s+)?could\s+(?:be|have\s+been)\s+worse\b", r"\beverything\s+happens\s+for\s+a\s+reason\b",
    r"\b(?:man|toughen|cheer)\s+up\b", r"\byou'?re\s+(?:just\s+)?(?:overreacting|being\s+dramatic)\b",
    r"\bdon'?t\s+be\s+(?:so\s+)?(?:sad|dramatic|negative)\b", r"\bstop\s+(?:being|worrying|overthinking|complaining)\b",
    r"\b(?:who|no\s*one|nobody)\s+cares\b", r"\bwhy\s+would\s+anyone\s+care\b",
    r"\b(?:it'?s|that'?s)\s+(?:probably\s+)?(?:nothing|not\s+a\s+big\s+deal|no\s+big\s+deal)\b",
    r"\bjust\s+(?:get|be|stop|relax|ignore|deal|forget)\b",
)

GENERIC = [
    (_rx(r"\bsending\s+(?:you\s+)?(?:hugs|love)\b", r"\bhang\s+in\s+there\b", r"\bstay\s+strong\b",
         r"\byou(?:'ve)?\s+got\s+this\b", r"\bthoughts\s+and\s+prayers\b",
         r"\b(?:things|it)\s+will\s+get\s+better\b"), [ER],
     "Stock phrase", "Kind, but generic. It could be sent to anyone, so it shows little about this person.",
     "Add something specific to their post: what you feel about what happened to them."),
    (_rx(r"\bi\s+(?:understand|know)\s+(?:exactly\s+)?how\s+you\s+feel\b",
         r"\bit\s+sounds\s+like\s+you(?:'re|\s+are)\s+going\s+through\s+a\s+lot\b"), [IP],
     "Generic understanding", "Claiming to understand is weak on its own. Strong understanding names their feeling or situation.",
     "Say what you understood: “It sounds like you feel left out since…”"),
]

ADVICE = _rx(r"\byou\s+(?:should|need\s+to|have\s+to|must|ought\s+to)\b", r"\bwhy\s+don'?t\s+you\b",
             r"\btry\s+to\b", r"\bhave\s+you\s+tried\b", r"^\s*just\b")

QUESTION_WORDS = re.compile(r"\b(?:who|what|when|where|why|how|which|do|does|did|are|is|was|were|have|has|"
                            r"can|could|would|will|should)\b", re.IGNORECASE)

TIPS = {
    ER: "Say how you feel about what happened to them: “I'm so sorry you lost your job, that sounds scary.”",
    IP: "Reflect what you understood: “It sounds like you feel stuck because…”, or relate a similar experience.",
    EX: "Ask a gentle, open question about their experience: “What has been the hardest part for you?”",
}


def _sentences(text):
    """(start, end, sentence) for each sentence, splitting after . ! ? and newlines."""
    out = []
    for m in re.finditer(r"[^.!?\n]+[.!?]*", text):
        if m.group().strip():
            out.append((m.start(), m.end(), m.group()))
    return out


def _all_matches(patterns, text):
    for p in patterns:
        for m in p.finditer(text):
            yield m.start(), m.end()


def _remove(text, span):
    a, b = span
    return re.sub(r"\s{2,}", " ", (text[:a] + " " + text[b:])).strip()


def check(seeker, reply, predictor, probs=None):
    """Return alerts for `reply`, most important first. `probs`: the predictor's output for this
    reply ({mech: (3,) probabilities}); computed if not given."""
    if probs is None:
        p = predictor.predict([seeker], [reply])
        probs = {m: p[m][0] for m in MECHS}
    level = {m: float(expected_level(np.asarray(probs[m])[None])[0]) for m in MECHS}
    alerts = []
    taken = []  # spans already explained, so one phrase gets one alert

    def free(span):
        return all(span[1] <= a or span[0] >= b for a, b in taken)

    for pats, mechs, title, msg, sug in NEGATED:
        for span in _all_matches(pats, reply):
            if free(span):
                taken.append(span)
                alerts.append(Alert("negated", "warning", title, msg, sug, span, mechs))

    for span in _all_matches(DISMISSIVE, reply):
        if free(span):
            taken.append(span)
            alerts.append(Alert("dismissive", "warning", "May sound dismissive",
                                f"“{reply[span[0]:span[1]]}” can make the person feel their problem is small.",
                                "Acknowledge the feeling first, then offer help if they want it.", span))

    # "I'm so sorry." as a whole sentence, or "sorry" repeated: generic emotional reaction
    sorry = [s for s in _sentences(reply) if re.search(r"\bsorry\b", s[2], re.I)]
    for a, b, s in sorry:
        if len(s.split()) <= 5 and free((a, b)):
            taken.append((a, b))
            alerts.append(Alert("generic", "info", "Generic apology",
                                "“Sorry” on its own is a weak reaction. Strong reactions say what you feel about their situation.",
                                "Add what you are sorry about: “I'm so sorry your friends stopped replying.”",
                                (a + len(s) - len(s.lstrip()), b), [ER]))
    if len(re.findall(r"\bsorry\b", reply, re.I)) >= 3:
        alerts.append(Alert("repeated", "info", "Repeated apology",
                            "Saying “sorry” many times doesn't add empathy, though models may score it higher.",
                            "Keep one apology and add something specific to their post.", None, [ER]))

    for pats, mechs, title, msg, sug in GENERIC:
        for span in _all_matches(pats, reply):
            if free(span):
                taken.append(span)
                alerts.append(Alert("generic", "info", title, msg, sug, span, mechs))

    # questions that are only a question mark (no question word), e.g. "That sucks?"
    bare_q = []
    for a, b, s in _sentences(reply):
        if s.rstrip().endswith("?") and not QUESTION_WORDS.search(s):
            bare_q.append((a + len(s) - len(s.lstrip()), b))

    # inflation check: remove each flagged phrase (or a bare "?") and rescore
    candidates = [(al.span, al.mechs or MECHS) for al in alerts if al.span and al.rule in ("negated", "generic")]
    q_variants = [(span, [EX]) for span in bare_q]
    variants, meta = [], []
    for span, mechs in candidates:
        variants.append(_remove(reply, span))
        meta.append((span, mechs, "phrase"))
    for span, mechs in q_variants:
        a, b = span
        sent = reply[a:b]
        variants.append(reply[:a] + sent.rstrip().rstrip("?") + "." + reply[b:])
        meta.append((span, mechs, "qmark"))
    if variants:
        out = predictor.predict([seeker] * len(variants), variants)
        for i, (span, mechs, kind) in enumerate(meta):
            for m in mechs:
                drop = level[m] - float(expected_level(out[m][i][None])[0])
                if drop >= INFLATION_DROP:
                    what = "the question mark" if kind == "qmark" else f"“{reply[span[0]:span[1]].strip()}”"
                    alerts.append(Alert(
                        "inflated", "warning", "Score may be inflated",
                        f"Most of your {MECH_NAMES[m]} score ({level[m]:.1f} of 2) comes from {what}: without it the "
                        f"score drops by {drop:.1f}. A human reader may rate this reply lower.",
                        "Don't rely on stock phrases or punctuation. Write something specific to their post.",
                        span, [m]))
                    break

    has_advice = any(True for _ in _all_matches(ADVICE, reply))
    if has_advice and level[ER] < MISSING_BELOW and level[IP] < MISSING_BELOW:
        alerts.append(Alert("advice_only", "warning", "Advice without acknowledgement",
                            "You give advice, but don't acknowledge how they feel. Advice first can feel dismissive.",
                            "Start by reflecting their feeling, then offer the advice gently.", None, [ER, IP]))

    if len(reply.split()) < SHORT_WORDS:
        alerts.append(Alert("short", "info", "Very short reply",
                            "Short replies can feel rushed or dismissive to someone who is struggling.",
                            "Add a sentence about their situation or a question about how they feel."))

    for m in MECHS:
        if level[m] <= MISSING_BELOW:
            alerts.append(Alert("missing", "info", f"No {MECH_NAMES[m]} yet",
                                f"The model sees little {MECH_NAMES[m].lower()} in this reply ({level[m]:.1f} of 2).",
                                TIPS[m], None, [m]))

    order = {"warning": 0, "info": 1}
    alerts.sort(key=lambda al: (order[al.severity], al.span[0] if al.span else 10 ** 9))
    return alerts
