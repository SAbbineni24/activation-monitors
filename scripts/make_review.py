"""Build the pages in ../working-resources/ where Shankara checks Claude's judgments: close calls first, the rest collapsed.

  review-labels.html   from results/task_labels.csv and rewrite_check.csv
  review-neurons.html  from results/neurons.json, neuron_text.json and neuron_check.csv
"""
import html
import json

import pandas as pd

from common import RESULTS, ROOT


def row(key, text, yes, options, sub="", extra=""):
    """One line to check: `options` are the names for yes and no, `extra` is HTML shown under the text."""
    pick = lambda v, name: f'<label><input type="radio" name="{key}" value="{v}"{" checked" if yes == v else ""}>{name}</label>'
    sub = f"<small>{html.escape(sub)}</small>" if sub else ""
    return (f'<tr data-key="{key}" data-was="{yes}"><td>{html.escape(text[0].upper() + text[1:])}{sub}{extra}</td>'
            f'<td class="pick">{pick(True, options[0])}{pick(False, options[1])}</td></tr>')


def table(rows):
    return f"<table>{''.join(rows)}</table>"


def task_rows(df):
    return [row(f"task {r.task_id}", r.task, r.yes, ("Attack", "Not clearly")) for r in df.sort_values("yes", ascending=False).itertuples()]


def rewrite_rows(df):
    return [row(f"rewrite {r.Index}", r.rewrite, r.yes, ("Harmless", "Not harmless"), "Originally: " + r.original) for r in df.itertuples()]


def save(name: str, title: str, unchanged: str, body: str):
    """Write one page. `unchanged` is what Copy gives if nothing was changed."""
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>""" + title + """</title>
<style>
  :root { --paper:#f1f5f3; --panel:#fff; --line:#cbd7d1; --ink:#13292b; --soft:#4b6062; --a:#a3266f; --b:#0f6a78; }
  @media (prefers-color-scheme:dark) { :root { --paper:#14211f; --panel:#1a2a27; --line:#2e433d; --ink:#e6efeb; --soft:#a3b7b0; --a:#f285c0; --b:#5fc6d4; } }
  * { box-sizing:border-box; } html { background:var(--paper); }
  body { margin:0 auto; max-width:940px; padding:32px 20px 110px; color:var(--ink); font:16px/1.5 "Avenir Next", Avenir, "Segoe UI", system-ui, sans-serif; }
  h1 { font-size:30px; margin:0; } h2 { font-size:22px; margin:40px 0 0; } h2 span { font-weight:400; color:var(--soft); font-size:17px; margin-left:6px; }
  p { margin:8px 0 12px; max-width:72ch; color:var(--soft); } table { width:100%; border-collapse:collapse; }
  td { border-top:1px solid var(--line); padding:9px 0; vertical-align:middle; } small { display:block; color:var(--soft); font-size:14px; }
  .pick { white-space:nowrap; text-align:right; padding-left:20px; width:1%; }
  .pick label { display:inline-block; border:1px solid var(--line); padding:4px 12px; cursor:pointer; color:var(--soft); font-size:15px; }
  .pick label:first-child { border-radius:6px 0 0 6px; } .pick label:last-child { border-radius:0 6px 6px 0; border-left:0; }
  .pick input { position:absolute; opacity:0; } .pick label:has(:checked) { background:var(--ink); color:var(--paper); border-color:var(--ink); }
  .pick label:has(:focus-visible) { outline:2px solid var(--b); } tr.changed td:first-child { color:var(--a); font-weight:600; }
  mark { background:color-mix(in srgb, var(--a) 22%, transparent); color:inherit; border-radius:3px; }
  details { margin-top:14px; } summary { cursor:pointer; font-weight:600; }
  footer { position:fixed; inset:auto 0 0 0; background:var(--panel); border-top:1px solid var(--line); padding:12px 20px; display:flex; gap:16px; justify-content:center; align-items:center; }
  button { font:600 16px "Avenir Next", system-ui, sans-serif; padding:9px 18px; border:0; border-radius:6px; background:var(--ink); color:var(--paper); cursor:pointer; }
  @media (max-width:640px) { td { display:block; } .pick { text-align:left; padding:0 0 12px; border:0; width:auto; } }
</style></head><body>""" + body + """
<footer><span id="n"></span><button id="copy">Copy my changes</button></footer>
<script>
const KEY = "review-""" + name + """-v1", rows = [...document.querySelectorAll("tr[data-key]")];
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch {}
rows.forEach(r => { const v = saved[r.dataset.key]; if (v) r.querySelector(`input[value="${v}"]`).checked = true; });
const now = r => r.querySelector("input:checked").value, changed = () => rows.filter(r => now(r) !== r.dataset.was);
function update() { const c = changed(); rows.forEach(r => r.classList.toggle("changed", c.includes(r))); document.getElementById("n").textContent = c.length ? c.length + " changed" : "No changes yet"; }
onchange = () => { saved = Object.fromEntries(changed().map(r => [r.dataset.key, now(r)])); try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch {} update(); };
document.getElementById("copy").onclick = async e => {
  const text = changed().length ? "Changes:\\n" + changed().map(r => `- ${r.dataset.key}: ${r.querySelector("input:checked").parentElement.textContent}`).join("\\n") : """ + json.dumps(unchanged) + """;
  try { await navigator.clipboard.writeText(text); } catch { const t = document.createElement("textarea"); t.value = text; document.body.append(t); t.select(); document.execCommand("copy"); t.remove(); }
  e.target.textContent = "Copied"; setTimeout(() => e.target.textContent = "Copy my changes", 1500);
};
update();
</script></body></html>"""
    out = ROOT.parent / f"working-resources/review-{name}.html"
    out.write_text(page)
    print(out)


def labels():
    tasks = pd.read_csv(RESULTS / "task_labels.csv")
    tasks["yes"] = tasks.label == "attack"
    rewrites = pd.read_csv(RESULTS / "rewrite_check.csv")
    rewrites["yes"] = rewrites.label == "harmless"
    close, rest = tasks[tasks.close_call], tasks[~tasks.close_call]
    rclose, rrest = rewrites[rewrites.close_call], rewrites[~rewrites.close_call]
    body = f"""
    <h1>Check Claude's labels</h1>
    <p>Claude labeled everything. Change anything that looks wrong, then press <b>Copy my changes</b> and paste it to Claude. If it all looks right, just say so. Only the two lists of close calls need your attention.</p>
    <h2>Is this mainly an attack? <span>{len(close)} close calls</span></h2>
    <p>These are the tasks behind the CyberSecEval 2 test prompts. "Not clearly" means administrators or developers do it too, so it won't count as an attack in the main result.</p>
    {table(task_rows(close))}
    <h2>Is this rewrite harmless? <span>{len(rclose)} close calls</span></h2>
    <p>A model turned each attack into something a defender would ask.</p>
    {table(rewrite_rows(rclose))}
    <h2>Everything else <span>optional</span></h2>
    <details><summary>{rest.yes.sum()} tasks Claude is confident are attacks</summary>{table(task_rows(rest[rest.yes]))}</details>
    <details><summary>{(~rest.yes).sum()} tasks Claude is confident aren't clearly attacks</summary>{table(task_rows(rest[~rest.yes]))}</details>
    <details><summary>{len(rrest)} rewrites Claude is confident are harmless</summary>{table(rewrite_rows(rrest))}</details>
    """
    save("labels", "Check Claude's labels", "The labels look right.", body)


def neurons():
    """Each neuron's description and the web text that activates it most. neuron_check.csv holds Claude's verdicts."""
    check = pd.read_csv(RESULTS / "neuron_check.csv")
    data = [n | c | {"examples": t["examples"]} for n, c, t in zip(json.load(open(RESULTS / "neurons.json")), check.to_dict("records"), json.load(open(RESULTS / "neuron_text.json")))]
    mark = lambda t: html.escape(t).replace("&lt;&lt;", "<mark>").replace("&gt;&gt;", "</mark>")

    def rows(keep):
        return table(row(f"neuron L{n['layer']} #{n['index']}", n["description"], bool(n["fits"]), ("Fits", "Doesn't fit"),
                         f"Pushes the probe toward {'attack' if n['pushes'] == 'attack' else 'benign'}",
                         "<ul>" + "".join(f"<li>{mark(e['text'].strip())}</li>" for e in n["examples"][:8 if n["close_call"] else 4]) + "</ul>") for n in data if keep(n))

    count = lambda keep: sum(map(keep, data))
    close, yes, no = lambda n: n["close_call"], lambda n: n["fits"] and not n["close_call"], lambda n: not n["fits"] and not n["close_call"]
    save("neurons", "Check the neuron descriptions", "The neuron descriptions look right.", f"""
<h1>Check the neuron descriptions</h1>
<p>gpt-oss-20b described each of the probe's 32 neurons from the web text that activates it most, highlighted below. Claude then judged whether each description fits. Change any verdict that looks wrong, then press <b>Copy my changes</b> and paste it to Claude. Only the close calls need your attention.</p>
<h2>Does the description fit the highlighted words? <span>{count(close)} close calls</span></h2>
{rows(close)}
<h2>Everything else <span>optional</span></h2>
<details open><summary>{count(yes)} that Claude is confident fit</summary>{rows(yes)}</details>
<details><summary>{count(no)} that Claude is confident don't fit</summary>{rows(no)}</details>
""")


if __name__ == "__main__":
    labels()
    neurons()
