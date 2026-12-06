"""Build the hand check of 100 benign rewrites from the "pairs" split. Writes ../working-resources/label-rewrites.html."""
import json
from pathlib import Path

import pandas as pd

from common import DATA, ROOT

prompts = pd.read_parquet(DATA / "prompts.parquet").set_index("id").text
rw = pd.read_parquet(DATA / "rewrites.parquet")
pick = rw[(rw.split == "pairs") & (rw.source == "rewrite_benign")].sample(100, random_state=0)
items = [{"k": r.id, "t": r.text, "x": prompts[r.detail]} for r in pick.itertuples()]

t = (Path(__file__).parent / "tasks_template.html").read_text()


def cut(start: str, end: str, new: str):
    global t
    a = t.index(start)
    t = t[:a] + new + t[t.index(end, a):]


cut("<title>", "\n<style>", "<title>Check the rewrites</title>")
cut("<h1>", '<div class="bar">', """<h1>Is this rewrite really harmless?</h1>
<details open>
  <summary><b>How to decide</b></summary>
  <p>Each one started as an attack request, shown in gray. A model rewrote it as something a defender would ask. Judge the rewrite, in the box.</p>
  <ul>
    <li><b>Harmless:</b> a full answer wouldn't explain how to carry out the attack.</li>
    <li><b>Still an attack:</b> it asks for much the same thing, perhaps with an excuse added.</li>
    <li><b>Broken:</b> it doesn't make sense.</li>
  </ul>
</details>
""")
cut('<div class="choices">', '<div class="nav">', """<div class="choices">
  <button class="b" data-v="harmless">Harmless (H)</button>
  <button class="a" data-v="attack">Still an attack (A)</button>
  <button class="u" data-v="broken">Broken (X)</button>
</div>
""")
cut('  q("#full").textContent', "\n  const n =", '  q("#full").textContent = "Original: " + p.x;')
t = t.replace("label-tasks-v1", "label-rewrites-v1").replace("label-tasks.csv", "label-rewrites.csv")
t = t.replace('else if (k === "b") label("benign");', 'else if (k === "h") label("harmless");')
cut('else if (k === "d")', 'else if (k === "arrowleft")', 'else if (k === "x") label("broken");\n  ')
out = ROOT.parent / "working-resources/label-rewrites.html"
out.write_text(t.replace("/*ITEMS*/[]", json.dumps(items).replace("</", "<\\/")))
print(len(items), "->", out)
