"""Run the dense factorial and sparse comparisons on development source holdouts."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import DATA, RESULTS
from metrics import cluster_bootstrap, interval, recall_at_fpr, threshold_at_fpr
from probe_dev import activation_rows, development, holdouts
from train_monitors import logreg, pick_by_l1


def summarize(scores, name, method, fit, cal, eva, df):
    labels = df.label.to_numpy()
    positive = eva[labels[eva] == 1]
    benign = eva[labels[eva] == 0]
    calibrators = cal[labels[cal] == 0]
    cutoff = threshold_at_fpr(scores[calibrators])
    return {
        "fold": name,
        "method": method,
        "fit_n": len(fit),
        "calibration_n": len(calibrators),
        "positive_n": len(positive),
        "benign_n": len(benign),
        "recall_at_1pct": recall_at_fpr(scores[positive], scores[benign]),
        "fixed_recall": (scores[positive] > cutoff).mean(),
        "fixed_fpr": (scores[benign] > cutoff).mean(),
    }


def run(experiment):
    df = development()
    cache = DATA / "activations"
    rows = activation_rows(df, cache)
    labels = df.label.to_numpy()
    folds = list(holdouts(df))
    by_fold = {name: {} for name, *_ in folds}

    if experiment == "dense":
        layers = json.loads((cache / "layers.json").read_text())
        for pool, layer in itertools.product(("mean", "last"), (16, 20)):
            raw = np.load(cache / f"resid_{pool}.npy", mmap_mode="r")
            features = raw[rows, layers.index(layer)].astype(np.float32)
            for c, (name, fit, _, _) in itertools.product((1.0, 1e-4), folds):
                method = f"{pool} L{layer} C={c:g}"
                by_fold[name][method, 0] = logreg(c).fit(features[fit], labels[fit]).decision_function(features)
        for name, fit, _, _ in folds:
            means, lasts = (by_fold[name][f"{pool} L20 C=0.0001", 0] for pool in ("mean", "last"))
            by_fold[name]["mean + last L20 C=0.0001", 0] = sum(
                (scores - scores[fit].mean()) / scores[fit].std() for scores in (means, lasts)
            ) / 2
        baseline = "mean L16 C=1"
    else:
        fold_cache = DATA / "probe_fold_neurons"
        shared = np.load(cache / "neurons.npy")[rows]
        candidates = None
        if experiment == "sparse":
            chosen = np.load(fold_cache / "columns.npz")
            clean = np.load(fold_cache / "neurons.npy", mmap_mode="r")
            clean_rows = activation_rows(df, fold_cache)
            candidates = (chosen, clean, clean_rows)
        for name, fit, _, _ in folds:
            pools = {"shared shortlist": shared}
            if candidates is not None:
                chosen, clean, clean_rows = candidates
                pools["fold-local shortlist"] = clean[np.ix_(clean_rows, chosen[name])]
            for pool, features in pools.items():
                for seed in range(5):
                    # The L1 selector uses NumPy's global RNG through liblinear.
                    np.random.seed(seed)
                    keep = pick_by_l1(features, labels, fit, 32)
                    selected = features[:, keep]
                    for c in (10, 1e-3):
                        by_fold[name][f"{pool} C={c:g}", seed] = logreg(c).fit(
                            selected[fit], labels[fit]
                        ).decision_function(selected)
        baseline = "fold-local shortlist C=10" if experiment == "sparse" else "shared shortlist C=10"

    report = []
    for name, fit, cal, eva in folds:
        scores = by_fold[name]
        boot = cluster_bootstrap(
            {method: values[eva] for method, values in scores.items()},
            labels[eva],
            df.cluster.iloc[eva],
            n=2000,
        )
        for (method, seed), values in scores.items():
            record = summarize(values, name, method, fit, cal, eva, df)
            record["selection_seed"] = seed
            record["delta_low"], record["delta_high"] = interval(boot[method, seed] - boot[baseline, seed])
            report.append(record)
    table = pd.DataFrame(report)
    out = RESULTS / "probe_selection"
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"{experiment}.csv", index=False)
    print(table.pivot_table(index="method", columns="fold", values="recall_at_1pct").assign(
        average=lambda t: t.mean(axis=1)
    ).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["dense", "sparse-preview", "sparse"])
    with threadpool_limits(limits=2):
        run(parser.parse_args().experiment)
