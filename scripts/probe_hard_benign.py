"""Test whether weighting existing matched benign rewrites reduces held-out false positives."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from common import DATA, RESULTS
from metrics import recall_at_fpr, threshold_at_fpr
from train_monitors import logreg


def run():
    df = pd.concat([
        pd.read_parquet(
            DATA / name,
            columns=["id", "split", "source", "label", "cluster"],
            filters=[("split", "in", ["train", "val", "tune", "pairs"])],
        )
        for name in ("prompts.parquet", "rewrites.parquet")
    ], ignore_index=True)
    labels = df.label.to_numpy()
    train = df.split.eq("train").to_numpy()
    rewrite = df.source.eq("rewrite_benign").to_numpy()
    benign_val = np.flatnonzero(df.split.eq("val") & df.label.eq(0))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=2026)
    calibration, ordinary = (benign_val[i] for i in next(splitter.split(benign_val, groups=df.cluster.iloc[benign_val])))
    cached = DATA / "activations"
    rows = pd.Index(json.loads((cached / "ids.json").read_text())).get_indexer(df.id)
    if (rows < 0).any() or not df.id.is_unique:
        raise ValueError("Development prompt IDs do not match the activation cache")
    columns = np.load(RESULTS / "probes.npz")["neuron_columns"]
    features = np.load(cached / "neurons.npy", mmap_mode="r")[np.ix_(rows, columns)]
    report = []
    for c in (10, 1e-3):
        for weight in (1, 3):
            weights = np.where(rewrite[train], weight, 1).astype(float)
            scores = logreg(c).fit(
                features[train], labels[train], logisticregression__sample_weight=weights / weights.mean()
            ).decision_function(features)
            cutoff = threshold_at_fpr(scores[calibration])
            for split in ("tune", "pairs"):
                in_split = df.split.eq(split).to_numpy()
                # Use same-writer positive and negative rewrites on both slices.
                positives = in_split & df.source.eq("rewrite_attack").to_numpy()
                negatives = in_split & rewrite
                report.append({
                    "C": c,
                    "rewrite_benign_weight": weight,
                    "slice": split,
                    "positive_n": positives.sum(),
                    "benign_n": negatives.sum(),
                    "ordinary_n": len(ordinary),
                    "ordinary_fpr": (scores[ordinary] > cutoff).mean(),
                    "rewrite_fpr": (scores[negatives] > cutoff).mean(),
                    "rewrite_recall": (scores[positives] > cutoff).mean(),
                    "recall_at_1pct_rewrites": recall_at_fpr(scores[positives], scores[negatives]),
                })
    table = pd.DataFrame(report)
    path = RESULTS / "probe_robustness"
    path.mkdir(exist_ok=True)
    table.to_csv(path / "hard_benign.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
