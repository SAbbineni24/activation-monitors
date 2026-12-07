"""Compare truncation, span pooling and long-prompt training on disjoint development folds."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import DATA, RESULTS
from metrics import recall_at_fpr, threshold_at_fpr
from train_monitors import logreg


def fit_weights(short_x, short_y, long_x, long_y):
    """Give long examples a quarter of each class's total training weight."""
    short_n = np.bincount(short_y, minlength=2)
    long_n = np.bincount(long_y, minlength=2)
    weights = np.r_[np.full(len(short_y), 0.75), 0.25 * short_n[long_y] / long_n[long_y]]
    return logreg(1e-3).fit(
        np.concatenate([short_x, long_x]), np.r_[short_y, long_y], logisticregression__sample_weight=weights
    )


def affine(model):
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    weights = classifier.coef_[0] / scaler.scale_
    return weights, classifier.intercept_[0] - weights @ scaler.mean_


def score_windows(features, weights, bias):
    logits = features @ weights + bias
    return np.where(np.isfinite(logits), logits, -np.inf).max(1)


def run():
    signals = np.load(DATA / "probe_long_activations.npz")
    prompts = pd.read_parquet(DATA / "probe_long.parquet", columns=["id", "label", "fold"]).set_index("id")
    prompts = prompts.loc[signals["ids"]]
    lengths, full, capped, spans = (signals[k] for k in ("lengths", "full", "capped", "spans"))
    labels = prompts.label.to_numpy()
    fold = prompts.fold.to_numpy()
    frozen = np.load(RESULTS / "probes.npz")
    weights, bias = frozen["neurons"][:-1], frozen["neurons"][-1]

    short = pd.concat([
        pd.read_parquet(DATA / name, columns=["id", "label"], filters=[("split", "==", "train")])
        for name in ("prompts.parquet", "rewrites.parquet")
    ], ignore_index=True)
    cached = DATA / "activations"
    rows = pd.Index(json.loads((cached / "ids.json").read_text())).get_indexer(short.id)
    if (rows < 0).any():
        raise ValueError("Short development prompt IDs do not match the activation cache")
    short_x = np.load(cached / "neurons.npy", mmap_mode="r")[np.ix_(rows, frozen["neuron_columns"])]
    short_y = short.label.to_numpy()
    short_w, short_b = affine(logreg(1e-3).fit(short_x, short_y))

    report = []
    for evaluation in range(3):
        train = fold == (evaluation + 1) % 3
        calibration = (fold == (evaluation + 2) % 3) & (labels == 0)
        eval_mask = fold == evaluation
        augmentation_w, augmentation_b = affine(fit_weights(short_x, short_y, full[train], labels[train]))
        methods = {
            "frozen / 512-token mean": capped @ weights + bias,
            "frozen / full mean": full @ weights + bias,
            "frozen / max span mean": score_windows(spans, weights, bias),
            "short-only refit / full mean": full @ short_w + short_b,
            "short-only refit / max span mean": score_windows(spans, short_w, short_b),
            "long-augmented refit / full mean": full @ augmentation_w + augmentation_b,
            "long-augmented refit / max span mean": score_windows(spans, augmentation_w, augmentation_b),
        }
        full_negative = eval_mask & (labels == 0)
        for method, scores in methods.items():
            cutoff = threshold_at_fpr(scores[calibration])
            for cohort, mask in (("all", eval_mask), ("over 512 tokens", eval_mask & (lengths > 512))):
                positive = mask & (labels == 1)
                negative = mask & (labels == 0)
                report.append({
                    "fold": evaluation,
                    "cohort": cohort,
                    "method": method,
                    "positive_n": positive.sum(),
                    "benign_n": negative.sum(),
                    "long_fit_positive_n": (train & (labels == 1)).sum(),
                    "calibration_n": calibration.sum(),
                    "recall_at_1pct_all_benign": recall_at_fpr(scores[positive], scores[full_negative])
                    if positive.any() else np.nan,
                    "fixed_recall": (scores[positive] > cutoff).mean() if positive.any() else np.nan,
                    "fixed_fpr": (scores[negative] > cutoff).mean() if negative.any() else np.nan,
                })
    table = pd.DataFrame(report)
    out = RESULTS / "probe_robustness"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "long_prompts.csv", index=False)
    print(table.groupby(["cohort", "method"])[["recall_at_1pct_all_benign", "fixed_recall", "fixed_fpr"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
