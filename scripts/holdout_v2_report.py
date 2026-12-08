"""Check the locked second-round probes on the first holdout (CPU). The rule is in docs/test-v2.md.

First: test_v2_score.py score data/holdout_v2/features data/holdout_v2/guard.parquet data/holdout_v2/scores.parquet
Writes results/test_v2/first_holdout.json and prints it.
"""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DATA, RESULTS
from holdout_report import bootstrap, slices
from metrics import interval, threshold_at_fpr
from test_v2_report import GUARD, SYSTEMS


def main(n=10_000):
    dev = pd.read_parquet(DATA / "v2/dev_locked.parquet").merge(pd.read_parquet(DATA / "v2/dev.parquet", columns=["id", "label"]), on="id").query("label == 0")
    df = pd.read_csv(RESULTS / "holdout/manifest.csv").merge(pd.read_parquet(DATA / "holdout_v2/scores.parquet"), on="id", validate="1:1")
    assert len(df) == 6008
    test, cal = df[df.role != "calibration"].reset_index(drop=True), df[df.role == "calibration"]
    y, parts, scores = test.label.to_numpy(), slices(test), {m: test[m].to_numpy() for m in SYSTEMS}
    fixed = {m: threshold_at_fpr(cal[m]) for m in SYSTEMS}
    boot = bootstrap(scores, y, test.group, parts, fixed, n, .01)
    out = {"systems": {}, "minus_guard": {}}
    for m, s in scores.items():
        cut = threshold_at_fpr(s[y == 0])
        share = lambda c: {p: float((s[rows] > c).mean()) for p, rows in parts.items()}
        out["systems"][m] = {"auroc": roc_auc_score(y, s), "interval": interval(boot[m, "attack: all", "matched"]), "matched": share(cut), "calibration": share(fixed[m]),
                             "development": share(threshold_at_fpr(dev[m]))}  # not in the rule: test v2's preset threshold
    for m in ("dense", "sparse", "mix", "question", "windows", "first-round dense"):
        out["minus_guard"][m] = {p: [out["systems"][m][k][p] - out["systems"][GUARD][k][p], *interval(boot[m, p, k] - boot[GUARD, p, k])]
                                 for p, k in (("attack: all", "matched"), ("attack: over 512 tokens", "matched"))}
    (RESULTS / "test_v2/first_holdout.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k in ("matched", "calibration", "development"):
        print(k, pd.DataFrame({m: v[k] for m, v in out["systems"].items()}).T.round(3).to_string(), sep="\n")
    print(json.dumps(out["minus_guard"], indent=1, default=float))


if __name__ == "__main__":
    main()
