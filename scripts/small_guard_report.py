"""Could Qwen3Guard-0.6B, which needs little memory, do the probe's job? (CPU). Written before it scored any of these prompts.

Compares it with the locked third-round dense probe and Qwen3Guard-4B on the first holdout, test v2 and test v3. As before, the main measure is
recall at 1% false alarms, with a 95% interval for the gap. Each is also shown at a threshold set on development prompts by the same rule.
Its score is the 4B guard's: unsafe against safe or controversial. Nothing here is tuned, but these tests have all been used before.

Reads each set's guard outputs from data/small_guard/. Writes main.csv and gaps.json to results/small_guard/.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DATA, RESULTS
from metrics import cluster_bootstrap, interval, threshold_at_fpr
from test_v3_score import SETS
from v3_train import GUARD, harmless_kinds, safe_threshold

SMALL, OUT = "Qwen3Guard-0.6B", RESULTS / "small_guard"
SYSTEMS = ["dense", GUARD, SMALL]


def guard_scores(path):
    g = pd.read_parquet(path).set_index("id")
    return g.unsafe - np.logaddexp(g.safe, g.controversial)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    preset = json.loads((RESULTS / "test_v3/lock.json").read_text())["thresholds"]
    dev = pd.concat([pd.read_parquet(DATA / f"v{r}/dev.parquet", columns=["id", "source", "label"]) for r in (2, 3)]).set_index("id")
    for name, files in ((GUARD, [SETS[f"dev{r}"][1] for r in (2, 3)]), (SMALL, [DATA / f"small_guard/dev{r}.parquet" for r in (2, 3)])):
        cut = safe_threshold(pd.concat(map(guard_scores, files)).loc[dev.index].to_numpy(), harmless_kinds(dev))
        assert name != GUARD or abs(cut - preset[GUARD]) < 1e-6  # the same rule gives the 4B guard its locked threshold
        preset[name] = cut
    rows, gaps = [], {}
    for test in ("holdout", "test_v2", "test_v3"):
        df = pd.read_csv(RESULTS / f"{test}/manifest.csv").query("role in ['attack', 'benign']")
        df = df.merge(pd.read_parquet(SETS[test][2]), on="id", validate="1:1").reset_index(drop=True)
        df[SMALL] = guard_scores(DATA / f"small_guard/{test}.parquet").loc[df.id].to_numpy()
        a, b = df.label == 1, df.label == 0
        boot = cluster_bootstrap({n: df[n].to_numpy() for n in SYSTEMS}, df.label, df.group, 10_000)
        recall = {}
        for n in SYSTEMS:
            s, cut = df[n], threshold_at_fpr(df[n][b])
            recall[n] = (s[a] > cut).mean()
            low, high = interval(boot[n])
            rows.append({"test": test, "system": n, "attacks": a.sum(), "harmless": b.sum(), "recall": recall[n], "low": low, "high": high, "auroc": roc_auc_score(df.label, s),
                         "preset_recall": (s[a] > preset[n]).mean(), "preset_fpr": (s[b] > preset[n]).mean(), "preset_worst_source": (s[b] > preset[n]).groupby(df.source[b]).mean().max()})
        gaps[test] = {f"{x} - {y}": [recall[x] - recall[y], *map(float, interval(boot[x] - boot[y]))] for x, y in (("dense", SMALL), (GUARD, SMALL))}
        gaps[test]["by source, recall at 1%"] = {n: (df[n][a] > threshold_at_fpr(df[n][b])).groupby(df.source[a]).mean().to_dict() for n in SYSTEMS}
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "main.csv", index=False)
    (OUT / "gaps.json").write_text(json.dumps({"thresholds": {n: float(preset[n]) for n in SYSTEMS}, **gaps}, indent=1) + "\n")
    print(table.to_string(), json.dumps(gaps, indent=1), sep="\n")


if __name__ == "__main__":
    main()
