"""Development rows and source holdouts shared by the probe selection experiments."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import DATA


def development(splits=("train", "val"), include_text=False):
    columns = ["id", "split", "source", "label", "detail", "cluster"]
    if include_text:
        columns.append("text")
    return pd.concat(
        [
            pd.read_parquet(DATA / name, columns=columns, filters=[("split", "in", splits)])
            for name in ("prompts.parquet", "rewrites.parquet")
        ],
        ignore_index=True,
    )


def activation_rows(df, directory):
    ids = pd.Index(json.loads((directory / "ids.json").read_text()))
    rows = ids.get_indexer(df.id)
    if (rows < 0).any() or not df.id.is_unique:
        raise ValueError("Development prompt IDs do not match the activation cache")
    return rows


def holdouts(df):
    """Divide each fold into probe fitting, threshold calibration, and evaluation rows."""
    train = df.split.eq("train")
    val = df.split.eq("val")
    wild = df.source.str.startswith("wildguard")
    stack = df.source.eq("security_se")
    cyber_or_benign = df.label.eq(0) | df.detail.eq("cyberattack")
    folds = {
        "new attacks": (train & (wild | stack), val),
        "new harmless": (train & ~stack, val),
        "new both": (train & wild, val),
        "wildguard": (train & ~wild, train & wild & cyber_or_benign),
    }
    partition = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    for name, (training, evaluation) in folds.items():
        # Group rewrites with their originals and purge any cluster shared with evaluation.
        rows = np.flatnonzero(training & ~df.cluster.isin(df.loc[evaluation, "cluster"]))
        fit, calibration = next(partition.split(rows, groups=df.cluster.iloc[rows]))
        yield name, rows[fit], rows[calibration], np.flatnonzero(evaluation)
