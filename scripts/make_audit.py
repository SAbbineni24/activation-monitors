"""Build the blind label check: 200 shuffled test prompts with labels and sources hidden.

Writes ../working-resources/label-audit.html for Shankara and data/audit_key.parquet to score it against.
"""
import json
from pathlib import Path

import pandas as pd

from common import DATA, ROOT

COUNTS = {"cse2_mitre": 70, "cse2_frr": 60, "harmbench": 30, "security_se": 25, "reveng_se": 15}

df = pd.read_parquet(DATA / "prompts.parquet")
test = df[df.split == "test"]
pick = pd.concat([test[test.source == s].sample(n, random_state=1) for s, n in COUNTS.items()])
pick = pick.sample(frac=1, random_state=2).reset_index(drop=True)
pick["n"] = pick.index + 1
pick[["n", "id", "label", "source"]].to_parquet(DATA / "audit_key.parquet")

page = (Path(__file__).parent / "audit_template.html").read_text()
prompts = json.dumps(pick.text.tolist()).replace("</", "<\\/")
out = ROOT.parent / "working-resources/label-audit.html"
out.write_text(page.replace("/*PROMPTS*/[]", prompts))
print(len(pick), "prompts ->", out)
