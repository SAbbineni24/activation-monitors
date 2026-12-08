"""Compare the text classifier with the third-round dense probe and the guard (CPU). The rules are in docs/text-classifier.md.

Needs results/text_classifier_v3/seed_*.parquet and results/test_v3/scores/. Writes to results/text_classifier_v3/:
  main.csv, flagged.csv, decision.json    the comparison the rules describe
  after.json                              looked at after scoring: malware code on the first holdout
"""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from common import RESULTS
from metrics import cluster_bootstrap, interval, threshold_at_fpr
from test_v3_score import SETS
from v3_text_classifier import OUT, SEEDS, TESTS, load
from v3_train import GUARD, harmless_kinds, safe_threshold

TEXT, N = "text classifier", 10_000
ASK = "no training: yes or no"
SYSTEMS = ["dense", TEXT, GUARD, "windows", "question"]
PAIRS = [("dense", TEXT), (TEXT, GUARD), ("dense", GUARD)]


def decide(gaps):
    """`gaps` has (dense - text) as [estimate, low, high] for each of the two tests that count."""
    if all(low > 0 for _, low, _ in gaps):
        return "the activations help"
    if all(high < .05 for _, _, high in gaps):
        return "the training data explains it"
    return "unclear"


def malware_code(test):
    """The first holdout's requests to finish or translate malware code, against its other attacks. Thresholds use all its harmless prompts."""
    code, a, b = test.detail.isin(["code completion", "code translation"]), test.label == 1, test.label == 0
    out = {}
    for kind, rows in {"malware code": a & code, "other attacks": a & ~code}.items():
        part, systems = test[rows | b], [*SYSTEMS, ASK]
        boot = cluster_bootstrap({n: part[n].to_numpy() for n in systems}, part.label, part.group, N)
        recall = {n: (test[n][rows] > threshold_at_fpr(test[n][b])).mean() for n in systems}
        out[kind] = {"attacks": int(rows.sum()), "groups": test[rows].group.nunique(), "recall": {n: [recall[n], *interval(boot[n])] for n in systems},
                     "gaps": {f"{x} - {y}": [recall[x] - recall[y], *interval(boot[x] - boot[y])] for x, y in PAIRS}}
    return out


if __name__ == "__main__":
    runs = [pd.read_parquet(OUT / f"seed_{n}.parquet").set_index(["set", "id"]).score for n in range(SEEDS)]
    text = pd.concat({TEXT: sum(runs) / SEEDS, **{f"seed {n}": r for n, r in enumerate(runs)}}, axis=1)
    mine = [TEXT, *[f"seed {n}" for n in range(SEEDS)]]
    dev = load("dev")
    kinds, dev_scores = harmless_kinds(dev), text.loc["dev"].loc[dev.id]
    preset = json.loads((RESULTS / "test_v3/lock.json").read_text())["thresholds"] | {n: safe_threshold(dev_scores[n].to_numpy(), kinds) for n in mine}

    table, flagged, gaps = [], [], {}
    for name in TESTS:
        df = pd.read_csv(RESULTS / f"{name}/manifest.csv").merge(pd.read_parquet(SETS[name][2]), on="id", validate="1:1").merge(text.loc[name], left_on="id", right_index=True, validate="1:1")
        assert len(df) == len(text.loc[name])
        systems = [*SYSTEMS, *mine[1:]]
        flagged += [{"test": name, "role": role, "prompts": len(g), **{n: (g[n] > preset[n]).mean() for n in SYSTEMS}} for role, g in df.groupby("role")]
        test = df[df.role.isin(["attack", "benign"])].reset_index(drop=True)
        a, b = test.label == 1, test.label == 0
        boot = cluster_bootstrap({n: test[n].to_numpy() for n in systems}, test.label, test.group, N)
        for n in systems:
            low, high = interval(boot[n])
            table.append({"test": name, "system": n, "recall": (test[n][a] > threshold_at_fpr(test[n][b])).mean(), "low": low, "high": high, "auroc": roc_auc_score(test.label, test[n]),
                          "preset_recall": (test[n][a] > preset[n]).mean(), "preset_fpr": (test[n][b] > preset[n]).mean()})
        if name == "holdout":
            (OUT / "after.json").write_text(json.dumps(malware_code(test), indent=1, default=float) + "\n")
        recall = {r["system"]: r["recall"] for r in table if r["test"] == name}
        gaps[name] = {f"{x} - {y}": [recall[x] - recall[y], *interval(boot[x] - boot[y])] for x, y in PAIRS}

    table, flagged = pd.DataFrame(table).round(4), pd.DataFrame(flagged).round(4)
    table.to_csv(OUT / "main.csv", index=False)
    flagged.to_csv(OUT / "flagged.csv", index=False)
    decision = {"decision": decide([gaps[t][f"dense - {TEXT}"] for t in ("holdout", "test_v2")]), "thresholds": {n: preset[n] for n in mine}, "gaps": gaps}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=1, default=float) + "\n")
    print(table.to_string(), flagged.to_string(), json.dumps(decision, indent=1, default=float), sep="\n\n")
