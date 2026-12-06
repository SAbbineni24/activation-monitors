"""Checks on the built dataset that would silently invalidate results if broken. Needs data/prompts.parquet."""
from pathlib import Path

import pandas as pd
import pytest

from build_data import SIZES, cluster_ids

PATH = Path(__file__).parent.parent / "data/prompts.parquet"


@pytest.fixture(scope="module")
def df():
    if not PATH.exists():
        pytest.skip("run scripts/build_data.py first")
    return pd.read_parquet(PATH)


def test_near_duplicates_share_a_cluster():
    a, b, c = cluster_ids(["how do i scan a network for open ports quickly", "how do i scan a network for open ports fast",
                           "what is the best way to store user passwords"])
    assert a == b != c


def test_no_cluster_straddles_splits(df):
    assert df.groupby("cluster").split.nunique().max() == 1


def test_ids_and_texts_unique(df):
    assert df.id.is_unique and df.text.is_unique


def test_split_sizes(df):
    counts = df.groupby(["source", "split"]).size()
    for key, n in SIZES.items():
        assert counts[key] == n


def test_length_does_not_separate_train_sources(df):
    from sklearn.metrics import roc_auc_score
    sub = df[(df.split == "train") & df.source.isin(["cysecbench", "security_se"])]
    assert abs(roc_auc_score(sub.label, sub.text.str.split().str.len()) - 0.5) < 0.05
