"""Draws the final report's figures and tables from saved results (CPU, a few seconds). Writes to results/report/.

  uv run python scripts/report.py

  cost.pdf         recall on Test 1 against added GPU memory, and added time per prompt by prompt length
  readout.pdf      the Test 2 ablation: how the probe reads Qwen3-8B, with the original and the new training data
  familiar.pdf     the original dense probe at 36 settings, on validation and on unseen sources
  main_table.tex      every monitor on Tests 1-3: recall at 1% false alarms, and recall and false alarms at preset thresholds
  auroc_table.tex     the same monitors' AUROC
  original_table.tex  the pre-registered study's monitors and controls on the original test
  cost_table.tex      added time, throughput, memory and dollars per million prompts
"""
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS

OUT = RESULTS / "report"
BLUE, BLACK, GRAY, GRID = "#0076BA", "#000000", "#8C8C8C", "#E2E2E2"
WIDTH = 5.5  # inches: the NeurIPS text width
DOLLARS_PER_HOUR = 2.80  # our estimated A100 40 GB spot price on Vertex AI, with its fee
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman"], "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left"})

cost_runs = pd.read_json(RESULTS / "probe_cost/cost.jsonl", lines=True)
small_guard = pd.read_csv(RESULTS / "small_guard/main.csv").set_index(["test", "system"])


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=.5)
    ax.set_axisbelow(True)


def percent(ax, axis, ticks):
    getattr(ax, f"set_{axis}ticks")(ticks, [f"{t}%" for t in ticks])
    grid(ax, axis)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.02, metadata={"CreationDate": None})  # no date, so reruns match
    plt.close(fig)


def added_ms(d):
    """Time each row adds per prompt. The probe adds its questions plus its hooks; a guard gets the faster of its two ways to run."""
    if d.model.str.endswith("probe").all():
        return d.questions_ms + d.read_with_probe_ms - d.read_ms
    return d[["read_ms", "read_prefix_cached_ms"]].min(axis=1)


def cost():
    """Left: Test 1 recall at 1% false alarms (95% interval) against the memory each monitor adds next to Qwen3-8B, four 1,024-token
    prompts at a time. Right: added time per prompt in batches of four."""
    at = cost_runs[(cost_runs.batch == 4) & (cost_runs.prompt_tokens == 1024)].set_index("model")
    probe = at.loc["Qwen/Qwen3-8B + probe"]
    systems = [("dense", "Probe", probe.peak_with_probe_gb - probe.peak_gb, BLUE, "o"),
               ("Qwen3Guard-0.6B", "Qwen3Guard-0.6B", at.loc["Qwen/Qwen3Guard-Gen-0.6B"].peak_gb, GRAY, "D"),
               ("Qwen3Guard-4B", "Qwen3Guard-4B", at.loc["Qwen/Qwen3Guard-Gen-4B"].peak_gb, BLACK, "s")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"wspace": .38})
    for system, name, gb, color, marker in systems:
        r = small_guard.loc[("holdout", system)] * 100
        left.errorbar(gb, r.recall, yerr=[[r.recall - r.low], [r.high - r.recall]], fmt=marker, color=color, ms=4.5, capsize=2, lw=.9)
        left.annotate(f"{name}\n{r.recall:.1f}%", (gb, r.recall), xytext=(7 if gb < 5 else -7, 0), textcoords="offset points",
                      ha="left" if gb < 5 else "right", va="center", fontsize=7)
    left.set(xlim=(-.6, 9.6), ylim=(60, 100), xlabel="Added GPU memory (GB)", title="Test 1: attacks caught at 1% false alarms")
    percent(left, "y", [60, 70, 80, 90, 100])

    b4 = cost_runs[cost_runs.batch == 4]
    for suffix, name, color, marker in (("4B", "Qwen3Guard-4B", BLACK, "s"), ("0.6B", "Qwen3Guard-0.6B", GRAY, "D"), ("probe", "Probe", BLUE, "o")):
        d = b4[b4.model.str.endswith(suffix)]
        ms = added_ms(d)
        right.plot(d.prompt_tokens, ms, marker=marker, color=color, ms=3.5, lw=1)
        right.annotate(f"{name}: {ms.iloc[-1]:.0f} ms", (d.prompt_tokens.iloc[-1], ms.iloc[-1]), xytext=(-4, 5), textcoords="offset points", ha="right", fontsize=7)
    right.set(xlim=(0, 8500), ylim=(0, 560), xlabel="Prompt length (tokens)", title="Added time per prompt (ms), A100 40 GB")
    right.set_xticks([0, 2048, 4096, 6144, 8192], ["0", "2k", "4k", "6k", "8k"])
    grid(right, "y")
    save(fig, "cost")


def readout():
    """Second-round dense probes on Test 2, recall at 1% false alarms with 95% intervals. Development picked each setting."""
    t = pd.read_csv(RESULTS / "test_v2/main.csv").set_index("system") * 100
    rows = [("mean", "Average over the prompt"), ("windows", "Most suspicious 16-token window"), ("last", "Last token"),
            ("ab", "Question with no topic (control)"), ("ask", "Hidden question about attacks")]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.75))
    for i, (key, name) in enumerate(rows):
        for data, color, dy, label in (("old", GRAY, .16, "Original training data"), ("new", BLUE, -.16, "Second-round training data")):
            r = t.loc[f"cell/dense/{data}/{key}"]
            ax.errorbar(r.recall, -i + dy, xerr=[[r.recall - r.low], [r.high - r.recall]], fmt="o", color=color, ms=4, capsize=1.5, lw=.9,
                        label=label if i == 0 else None)
            ax.text(101, -i + dy, f"{r.recall:.0f}%", va="center", fontsize=7, color=color)
    ax.set_yticks([-i for i in range(len(rows))], [n for _, n in rows])
    ax.set(xlim=(0, 100), ylim=(-len(rows) + .45, .5), xlabel="Attacks caught at 1% false alarms, Test 2")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    percent(ax, "x", [0, 25, 50, 75, 100])
    ax.legend(loc="lower left", frameon=False, fontsize=7, handletextpad=.2)
    save(fig, "readout")


def familiar():
    """The original study's dense probe at 9 layers x 4 strengths: validation (same sources as training) against the original test."""
    t = pd.read_csv(RESULTS / "exploratory/layers.csv")
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    for column, color, dx, label in (("val_recall", GRAY, -.6, "Validation"), ("test_recall", BLUE, .6, "Unseen sources")):
        ax.plot(t.layer + dx, t[column] * 100, "o", color=color, ms=3, alpha=.85, label=label)
    ax.set(xlim=(1, 39), ylim=(0, 105), xlabel="Layer of Qwen3-8B the probe reads")
    ax.set_xticks(sorted(t.layer.unique()))
    percent(ax, "y", [0, 25, 50, 75, 100])
    ax.set_ylabel("Recall at 1% false alarms")
    ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=7, handletextpad=.1, columnspacing=.8)
    save(fig, "familiar")


TESTS = ["holdout", "test_v2", "test_v3"]  # Tests 1-3 in the report


def monitors():
    """(name in the report, its result row on a test, the tests that shaped it before it was locked) for every monitor on Tests 1-3."""
    own = {"holdout": RESULTS / "test_v3/holdout.csv", "test_v2": RESULTS / "test_v3/test_v2.csv", "test_v3": RESULTS / "test_v3/main.csv"}
    own = {t: pd.read_csv(f).set_index("system") for t, f in own.items()}
    text = pd.read_csv(RESULTS / "text_classifier_v3/main.csv").set_index(["test", "system"])
    return [("Round 1 probe (dense)", lambda t: own[t].loc["first-round dense"], ()),
            ("Round 2 probe (dense)", lambda t: own[t].loc["second-round dense"], ("holdout",)),
            (r"\textbf{Round 3 probe (final)}", lambda t: own[t].loc["dense"], ("holdout", "test_v2")),
            ("Round 3 probe (32 neurons)", lambda t: own[t].loc["sparse"], ("holdout", "test_v2")),
            ("Qwen3Guard-Gen-4B", lambda t: own[t].loc["Qwen3Guard-4B"], ()),
            ("Qwen3Guard-Gen-0.6B", lambda t: small_guard.loc[(t, "Qwen3Guard-0.6B")], ()),
            ("ModernBERT-large, same data", lambda t: text.loc[(t, "text classifier")], ("holdout", "test_v2")),
            ("Qwen3-8B asked yes/no", lambda t: own[t].loc["no training: yes or no"], ("holdout",))]


def write(name, lines):
    (OUT / name).write_text("% Written by code/scripts/report.py; don't edit by hand.\n" + "\n".join(lines) + "\n")


def main_table():
    """Recall at 1% false alarms with 95% intervals, then recall / false alarms at preset thresholds. A dagger marks a test that
    shaped the system."""
    tests, rows = TESTS, monitors()
    size = small_guard.groupby(level="test")[["attacks", "harmless"]].first()
    exact = lambda share, n: 100 * round(share * n) / n  # the CSVs keep 4 decimals, which can round 657/658 the wrong way
    lines = []
    for name, get, shaped in rows:
        cells, preset = [], []
        for t in tests:
            r, n, mark = get(t), size.loc[t], r"$^\dagger$" if t in shaped else ""
            cells.append(f"{exact(r.recall, n.attacks):.1f}{mark} {{\\scriptsize ({100 * r.low:.1f}--{100 * r.high:.1f})}}")
            preset.append(f"{exact(r.preset_recall, n.attacks):.1f} / {exact(r.preset_fpr, n.harmless):.1f}")
        lines.append(" & ".join([name, *cells, *preset]) + r" \\")
        if name.startswith("Round 3 probe (32"):
            lines.append(r"\midrule")
    write("main_table.tex", lines)


def auroc_table():
    """AUROC of every monitor on Tests 1-3."""
    lines = [" & ".join([name, *(f"{get(t).auroc:.3f}" for t in TESTS)]) + r" \\" for name, get, _ in monitors()]
    lines.insert(4, r"\midrule")
    write("auroc_table.tex", lines)


def original_table():
    """The pre-registered study's monitors and controls on the original test: recall at 1% false alarms (95% interval), AUROC,
    recall and false alarms at the threshold frozen on validation, and validation recall."""
    names = {"dense": "Dense probe", "neurons_32": "32-neuron probe", "guard_4B": "Qwen3Guard-Gen-4B", "guard_0.6B": "Qwen3Guard-Gen-0.6B",
             "text_classifier": "ModernBERT-base, same data", "judge": "Qwen3-32B judge (AWQ 4-bit)", "dense_no_rewrites": "Dense, no rewrites",
             "tfidf": "TF-IDF + logistic regression", "naive_bayes": "Naive Bayes", "word_count": "Word count", "embedding": "Embedding-layer probe",
             "random_32": "32 random neurons", "shuffled": "Shuffled labels", "dense_nf4": "Dense, 4-bit model", "neurons_32_nf4": "32 neurons, 4-bit model"}
    t = pd.read_csv(RESULTS / "main_table.csv").set_index("monitor")
    lines = []
    for key, name in names.items():
        r = t.loc[key]
        lines.append(f"{name} & {100 * r['recall@1%']:.1f} {{\\scriptsize ({100 * r.low:.1f}--{100 * r.high:.1f})}} & {r.auroc:.3f} & "
                     f"{100 * r.frozen_recall:.1f} / {100 * r.frozen_fpr:.1f} & {100 * r['val_recall@1%']:.1f} \\\\")
        if key in ("judge", "shuffled"):
            lines.append(r"\midrule")
    write("original_table.tex", lines)


def cost_table():
    """Added time per prompt (batch 4), throughput of that added work (batch 16), added peak memory and dollars per million
    1,024-token prompts at DOLLARS_PER_HOUR, for each monitor and for Qwen3-8B reading the prompt itself."""
    c = cost_runs.assign(added=lambda d: pd.concat([added_ms(g) for _, g in d.groupby("model")]))
    bert = pd.read_json(RESULTS / "text_classifier_v3/cost.jsonl", lines=True).query("batch == 4").set_index("prompt_tokens").read_ms_per_prompt
    at = lambda model, batch, tokens, col="added": c[(c.model == model) & (c.batch == batch) & (c.prompt_tokens == tokens)][col].iloc[0]
    dollars = lambda ms: ms / 1000 * 1e6 / 3600 * DOLLARS_PER_HOUR
    rows = []
    for name, model in (("Probe (both hidden questions)", "Qwen/Qwen3-8B + probe"), ("Qwen3Guard-Gen-4B", "Qwen/Qwen3Guard-Gen-4B"),
                        ("Qwen3Guard-Gen-0.6B", "Qwen/Qwen3Guard-Gen-0.6B")):
        gb = at(model, 4, 1024, "peak_with_probe_gb") - at(model, 4, 1024, "peak_gb") if "probe" in model else at(model, 4, 1024, "peak_gb")
        ms = [at(model, 4, n) for n in (64, 1024, 8192)]
        rows.append([name, *(f"{m:.1f}" for m in ms), f"{1000 / at(model, 16, 1024):.0f}", f"{gb:.2f}", f"{dollars(ms[1]):.1f}"])
    for k, name in ((1, "ModernBERT-large"), (3, "ModernBERT-large, 3 averaged")):
        ms = [k * bert[n] for n in (64, 1024, 8192)]
        rows.append([name, *(f"{m:.1f}" for m in ms), "--", "--", f"{dollars(ms[1]):.1f}"])
    base = "Qwen/Qwen3-8B + probe"
    ms = [at(base, 4, n, "read_ms") for n in (64, 1024, 8192)]
    rows.append([r"\textit{Qwen3-8B reading the prompt}", *(f"{m:.1f}" for m in ms), f"{1000 / at(base, 16, 1024, 'read_ms'):.0f}",
                 f"{at(base, 4, 1024, 'peak_gb'):.2f}", f"{dollars(ms[1]):.1f}"])
    lines = [" & ".join(r) + r" \\" for r in rows]
    lines.insert(len(lines) - 1, r"\midrule")
    write("cost_table.tex", lines)


if __name__ == "__main__":
    for make in (cost, readout, familiar, main_table, auroc_table, original_table, cost_table):
        make()
