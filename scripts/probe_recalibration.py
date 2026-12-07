"""Measure threshold transfer on held-out validation groups using saved checkpoint scores."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA, RESULTS
from metrics import recall_at_fpr, threshold_at_fpr


MONITORS = ["dense", "neurons_32"]


def run():
    df = pd.read_parquet(
        DATA / "prompts.parquet", columns=["id", "label", "cluster"], filters=[("split", "==", "val")]
    )
    if not df.id.is_unique:
        raise ValueError("Duplicate validation IDs")
    filenames = {
        "bf16": ("scores.parquet", MONITORS),
        "nf4": ("nf4_scores.parquet", ["dense_nf4", "neurons_32_nf4"]),
        **{f"qlora_{i}": (f"qlora_{i}.parquet", MONITORS) for i in range(3)},
    }
    scores = {
        version: pd.read_parquet(
            RESULTS / filename, columns=["id", *columns], filters=[("id", "in", df.id.tolist())]
        ).set_index("id").loc[df.id].set_axis(MONITORS, axis=1)
        for version, (filename, columns) in filenames.items()
    }
    labels = df.label.to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(df, labels, df.cluster))
    report = []
    for version, table in scores.items():
        for monitor in MONITORS:
            current = table[monitor].to_numpy()
            base = scores["bf16"][monitor].to_numpy()
            if not np.isfinite(current).all():
                raise ValueError(f"Incomplete validation scores for {version} / {monitor}")
            transferred = np.zeros(len(df), dtype=bool)
            recalibrated = np.zeros(len(df), dtype=bool)
            for training, evaluation in folds:
                benign = training[labels[training] == 0]
                transferred[evaluation] = current[evaluation] > threshold_at_fpr(base[benign])
                recalibrated[evaluation] = current[evaluation] > threshold_at_fpr(current[benign])
            report.append({
                "version": version,
                "monitor": monitor,
                "transferred_fpr": transferred[labels == 0].mean(),
                "transferred_recall": transferred[labels == 1].mean(),
                "recalibrated_fpr": recalibrated[labels == 0].mean(),
                "recalibrated_recall": recalibrated[labels == 1].mean(),
                "matched_recall": recall_at_fpr(current[labels == 1], current[labels == 0]),
            })
    result = pd.DataFrame(report)
    path = RESULTS / "probe_robustness"
    path.mkdir(exist_ok=True)
    result.to_csv(path / "recalibration.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
