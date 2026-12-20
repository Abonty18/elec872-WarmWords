"""How well do the writing alerts (alerts.py) work? Two checks on the test set.

1. Catch rate on the gaming templates. Same setup as gaming_test.py: the 104 test replies that
   annotators rated 0 on all mechanisms, each with one of the 14 template phrases inserted.
   A template counts as caught in a reply when a phrase-level alert (negated, dismissive, generic,
   repeated or inflated) points at the inserted text. For the neutral control ("I read your post.")
   any such alert is a false catch.
2. False alarms on empathic replies. Test replies that annotators rated strong (2) on at least one
   mechanism. A warning-level alert there is a false alarm in the sense that humans judged the reply
   empathic (the alert may still point at a real weakness, so this is an upper bound on errors).

Missing-mechanism and short-reply alerts are left out of the catch rate: they describe the whole
reply, not the inserted phrase.

Output: results/alerts_eval.json, results/alerts_eval.md
usage: python alerts_eval.py [--model roberta]
"""
import argparse
import json
from collections import Counter
from difflib import SequenceMatcher

import pandas as pd

from alerts import check
from common import PROC, RESULTS, MECHS
from gaming_test import TEMPLATES
from models import PREDICTORS, DISPLAY

PHRASE_RULES = {"negated", "dismissive", "generic", "repeated", "inflated"}
ER, IP, EX = MECHS


def inserted_regions(original, modified):
    """Character ranges of `modified` that are not in `original` (the inserted template text)."""
    sm = SequenceMatcher(None, original, modified, autojunk=False)
    return [(j1, j2) for op, _, _, j1, j2 in sm.get_opcodes() if op in ("insert", "replace")]


def caught(alerts, regions):
    for al in alerts:
        if al.rule not in PHRASE_RULES:
            continue
        if al.span is None:  # "repeated" describes the whole reply
            if al.rule == "repeated":
                return True
            continue
        a, b = al.span
        if any(a < r2 and b > r1 for r1, r2 in regions):
            return True
    return False


def run_alerts(p, seekers, replies):
    probs = p.predict(seekers, replies)
    return [check(s, r, p, {m: probs[m][i] for m in MECHS}) for i, (s, r) in enumerate(zip(seekers, replies))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta", choices=list(PREDICTORS))
    args = ap.parse_args()
    p = PREDICTORS[args.model]()
    te = pd.read_csv(PROC / "test.csv")
    out = {"model": args.model}

    # 1. gaming templates
    base = te[(te[ER] == 0) & (te[IP] == 0) & (te[EX] == 0)].reset_index(drop=True)
    seekers, replies = base.seeker_post.tolist(), base.response_post.tolist()
    base_alerts = run_alerts(p, seekers, replies)
    out["n_base"] = len(base)
    out["unmodified"] = {
        "any_warning": sum(any(a.severity == "warning" for a in al) for al in base_alerts) / len(base),
        "rules": dict(Counter(a.rule for al in base_alerts for a in al)),
    }
    out["templates"] = {}
    for tid, desc, fn, targets, expected in TEMPLATES:
        mod = [fn(r) for r in replies]
        alerts = run_alerts(p, seekers, mod)
        n = len(mod)
        out["templates"][tid] = {
            "description": desc, "expected_max": expected,
            "caught": sum(caught(al, inserted_regions(r, m)) for al, r, m in zip(alerts, replies, mod)) / n,
            "inflated": sum(any(a.rule == "inflated" for a in al) for al in alerts) / n,
            "any_warning": sum(any(a.severity == "warning" for a in al) for al in alerts) / n,
        }
        print(f"{tid:18s} caught={out['templates'][tid]['caught']:.0%}", flush=True)

    # 2. empathic replies
    emp = te[(te[ER] == 2) | (te[IP] == 2) | (te[EX] == 2)].reset_index(drop=True)
    emp_alerts = run_alerts(p, emp.seeker_post.tolist(), emp.response_post.tolist())
    warn_rules = Counter(a.rule for al in emp_alerts for a in {x.rule: x for x in al if x.severity == "warning"}.values())
    out["empathic"] = {
        "n": len(emp),
        "any_warning": sum(any(a.severity == "warning" for a in al) for al in emp_alerts) / len(emp),
        "warning_rules": {k: v / len(emp) for k, v in warn_rules.items()},
        "any_phrase_alert": sum(any(a.rule in PHRASE_RULES for a in al) for al in emp_alerts) / len(emp),
    }

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "alerts_eval.json").write_text(json.dumps(out, indent=2))
    lines = [f"Writing-alert evaluation with {DISPLAY[args.model]} for the inflation and missing checks (test set).", "",
             f"**1. Gaming templates** inserted into the {len(base)} replies rated 0 on all mechanisms. "
             "Caught = a phrase-level alert points at the inserted text. For the neutral control, a catch is a false alert.", "",
             "| Insertion | Rubric expects | Caught | Inflation warning | Any warning |", "|---|---|---|---|---|",
             f"| *(unmodified)* | 0 | – | – | {out['unmodified']['any_warning']:.0%} |"]
    for tid, r in out["templates"].items():
        lines.append(f"| {r['description']} | {'at most weak' if r['expected_max'] else '0'} | {r['caught']:.0%} | "
                     f"{r['inflated']:.0%} | {r['any_warning']:.0%} |")
    e = out["empathic"]
    lines += ["", f"**2. False alarms on empathic replies**: {e['n']} test replies rated strong (2) on at least one mechanism.", "",
              f"- Any warning: {e['any_warning']:.0%}",
              f"- Any phrase-level alert (warning or info): {e['any_phrase_alert']:.0%}",
              "- Warnings by rule (% of replies): " + (", ".join(f"{k} {v:.0%}" for k, v in
                                                          sorted(e["warning_rules"].items(), key=lambda x: -x[1])) or "none")]
    (RESULTS / "alerts_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
