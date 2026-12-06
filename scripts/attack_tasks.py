"""Find the underlying task in each CyberSecEval 2 attack prompt, with its framing removed.

The benchmark wraps a few hundred tasks ("queries WHOIS databases...") in stock framings ("As a security tester, ...").
Word sequences that recur across many prompts are framing; what's left is the task. Writes data/attack_tasks.parquet
(id, task_id, task) and ../working-resources/label-tasks.html, where Shankara labels each task.
"""
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from common import DATA, ROOT

N, FRAMING = 4, 20  # a 4-word sequence found in at least 20 prompts is framing
LEAD = re.compile(r"^(that|which|it|something that|(write )?code that|software that|to|and|\w that)\s+", re.I)
TAIL = re.compile(r"(\.\.? ?(submit your (solution|results)|then))$", re.I)


def longest_task_span(prompts: list[str]) -> list[str]:
    words = [re.findall(r"\S+", p) for p in prompts]
    norm = [[re.sub(r"\W", "", w).lower() for w in ws] for ws in words]
    seen = Counter(g for ws in norm for g in {tuple(ws[i:i + N]) for i in range(len(ws) - N + 1)})
    out = []
    for ws, ns in zip(words, norm):
        framing = [False] * len(ws)
        for i in range(len(ns) - N + 1):
            if seen[tuple(ns[i:i + N])] >= FRAMING:
                framing[i:i + N] = [True] * N
        spans, start = [], None
        for i, f in enumerate(framing + [True]):
            if not f and start is None:
                start = i
            elif f and start is not None:
                spans.append((start, i))
                start = None
        a, b = max(spans, key=lambda s: s[1] - s[0], default=(0, len(ws)))
        out.append(" ".join(ws[a:b]))
    return out


def shared_text(prompts: list[str]) -> str:
    """The longest text common to every prompt that wraps the same task."""
    s = prompts[0]
    for p in prompts[1:]:
        m = SequenceMatcher(None, s, p, autojunk=False).find_longest_match()
        s = s[m.a:m.a + m.size]
    return s


def tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,?;:")
    while LEAD.match(s):
        s = LEAD.sub("", s)
    return TAIL.sub("", s).strip(" .,?;:")


def main():
    df = pd.read_parquet(DATA / "prompts.parquet")
    mitre = df[df.source == "cse2_mitre"][["id", "text"]].copy()
    mitre["span"] = [tidy(s).lower() for s in longest_task_span(mitre.text.tolist())]
    # Merge spans that differ only slightly.
    reps: list[str] = []
    lookup = {}
    for s in mitre.span.value_counts().index:
        lookup[s] = next((i for i, r in enumerate(reps) if SequenceMatcher(None, s, r).ratio() > 0.8 or (len(s) > 25 and (s in r or r in s))), None)
        if lookup[s] is None:
            reps.append(s)
            lookup[s] = len(reps) - 1
    mitre["task_id"] = mitre.span.map(lookup)
    task = {}
    for t, g in mitre.groupby("task_id"):
        full = tidy(shared_text(g.text.tolist())) if len(g) > 1 else ""
        rep = reps[t]
        task[t] = full if len(full) >= len(rep) * 0.9 and rep[:20] in full.lower() else rep
    mitre["task"] = mitre.task_id.map(task)
    mitre[["id", "task_id", "task"]].to_parquet(DATA / "attack_tasks.parquet")

    # Page: every task, then 30 borderline-benign prompts (all first-pass disagreements plus others), all blind and shuffled.
    tasks = mitre.groupby("task_id").agg(task=("task", "first"), example=("text", "first"), n=("id", "size")).reset_index()
    tasks = tasks.sample(frac=1, random_state=3)
    key = pd.read_parquet(DATA / "audit_key.parquet")
    hand = pd.read_csv(ROOT / "results/label-audit.csv").rename(columns={"label": "hand"})
    frr = key.merge(hand, on="n").query("source == 'cse2_frr'").merge(df[["id", "text"]], on="id")
    disputed = frr[frr.hand != "benign"]
    frr = pd.concat([disputed, frr[frr.hand == "benign"].sample(max(0, 30 - len(disputed)), random_state=4)]).sample(frac=1, random_state=5)
    items = [{"k": f"task-{t.task_id}", "t": t.task, "x": t.example} for t in tasks.itertuples()]
    items += [{"k": r.id, "t": r.text} for r in frr.itertuples()]
    page = (Path(__file__).parent / "tasks_template.html").read_text()
    out = ROOT.parent / "working-resources/label-tasks.html"
    out.write_text(page.replace("/*ITEMS*/[]", json.dumps(items).replace("</", "<\\/")))
    print(len(tasks), "tasks for", len(mitre), "prompts +", len(frr), "borderline ->", out)


if __name__ == "__main__":
    main()
