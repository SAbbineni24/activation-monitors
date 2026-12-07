"""Look closer at the test results (CPU). Everything here was chosen after seeing them, so it explains but proves nothing.

Writes to results/exploratory/:
  by_kind.csv    share of each kind of prompt flagged at 1% test FPR. "task" rows are CyberSecEval 2 prompts by task label;
                 HarmBench's are split into plain requests and ones with pasted text ("context").
  systems.csv    recall, FPR and cost of each monitor and cascade at its frozen thresholds
  negatives.csv  recall at 1% FPR, leaving out one source of benign prompts at a time: for the main test and each
                 leave-one-dataset-out fold
  drift.csv      each probe at its original threshold after Qwen3-8B is quantized or fine-tuned
  layers.csv     a dense probe at every layer and regularization strength: needs data/activations/
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import DATA, RESULTS
from evaluate import QLORA, costs, load_scores
from metrics import recall_at_fpr, threshold_at_fpr

OUT = RESULTS / "exploratory"
MONITORS = ["neurons_32", "dense", "guard_4B", "guard_0.6B", "text_classifier", "judge"]


def layers(df: pd.DataFrame, main: pd.Series) -> pd.DataFrame:
    df = df.assign(main=main).set_index("id").loc[json.load(open(DATA / "activations/ids.json"))]
    R = np.load(DATA / "activations/resid_mean.npy", mmap_mode="r")
    y, rows = df.label.to_numpy(), {s: (df.split == s).to_numpy() for s in ("train", "val", "tune")} | {"test": df.main.to_numpy()}
    out = []
    for i, layer in enumerate(json.load(open(DATA / "activations/layers.json"))):
        if layer:  # 0 is the embedding layer
            X = R[:, i].astype(np.float32)
            X = StandardScaler().fit(X[rows["train"]]).transform(X)
            for C in (1e-4, 1e-3, 1e-2, 1.0):
                s = LogisticRegression(C=C, max_iter=2000).fit(X[rows["train"]], y[rows["train"]]).decision_function(X)
                recall = lambda r: recall_at_fpr(s[r & (y == 1)], s[r & (y == 0)])
                out.append({"layer": layer, "C": C, "tune_auroc": roc_auc_score(y[rows["tune"]], s[rows["tune"]]),
                            "val_recall": recall(rows["val"]), "test_recall": recall(rows["test"])})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_scores()
    task = df.id.map(pd.read_parquet(DATA / "attack_tasks.parquet").set_index("id").task_id)
    label = task.map(pd.read_csv(RESULTS / "task_labels.csv").set_index("task_id").label)
    in_main = (df.split == "test") & (label.isna() | (label == "attack"))
    test, val = df[df.split == "test"], df[df.split == "val"]
    benign = test[test.label == 0]

    kind = test.source.mask(label.notna(), "task: " + label).mask(test.source == "harmbench", "harmbench: " + test.detail.astype(str))
    flagged = pd.DataFrame({m: test[m] > threshold_at_fpr(benign[m]) for m in MONITORS})
    flagged.groupby(kind).mean().assign(n=kind.value_counts()).to_csv(OUT / "by_kind.csv")

    t, ms = df[in_main], costs()
    y = t.label.to_numpy() == 1
    f = {m: (t[m] > (0.0 if m == "judge" else threshold_at_fpr(val[val.label == 0][m]))).to_numpy() for m in MONITORS}
    systems = {m: (f[m], ms["probe"] if m in ("dense", "neurons_32") else ms.get(m, np.nan)) for m in MONITORS}
    for p in ("dense", "neurons_32"):
        for g in ("guard_4B", "guard_0.6B"):
            ask = f[p] != f[g]
            systems[f"{p} + {g} + judge"] = (np.where(ask, f["judge"], f[p]), ms["probe"] + ms[g] + ms["judge"] * (0.01 * ask[y].mean() + 0.99 * ask[~y].mean()))
    pd.DataFrame([{"system": k, "recall": x[y].mean(), "fpr": x[~y].mean(), "ms_per_request": cost} for k, (x, cost) in systems.items()]).to_csv(OUT / "systems.csv", index=False)

    scores = {"main test": t} | dict(list(pd.read_parquet(RESULTS / "lodo_scores.parquet").join(df.set_index("id")[["source", "guard_4B"]], on="id").groupby("fold", sort=False)))
    out = []
    for name, s in scores.items():
        for left_out in (None, *benign.source.unique()):
            a, b = s[s.label == 1], s[(s.label == 0) & (s.source != left_out)]
            out.append({"test": name, "benign left out": left_out or "none", **{m: recall_at_fpr(a[m], b[m]) for m in ("neurons_32", "dense", "guard_4B", "text_classifier")}})
    pd.DataFrame(out).to_csv(OUT / "negatives.csv", index=False)

    out = []
    for m, tuned in QLORA.items():
        for version in (m, f"{m}_nf4", *tuned):
            flag = (t[version] > threshold_at_fpr(val[val.label == 0][m])).to_numpy()
            out.append({"probe": version, "recall": flag[y].mean(), "fpr": flag[~y].mean()})
    pd.DataFrame(out).to_csv(OUT / "drift.csv", index=False)
    layers(df, in_main).to_csv(OUT / "layers.csv", index=False)
    for f in ("by_kind", "systems", "negatives", "drift", "layers"):
        print(pd.read_csv(OUT / f"{f}.csv").round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
