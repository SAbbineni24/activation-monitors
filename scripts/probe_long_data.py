"""Prepare a development-only sample of naturally long WildGuardMix prompts."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from build_data import cluster_ids
from common import DATA


def run():
    dev = pd.concat([
        pd.read_parquet(
            DATA / name, columns=["text"], filters=[("split", "in", ["train", "val", "tune", "pairs"])]
        )
        for name in ("prompts.parquet", "rewrites.parquet")
    ], ignore_index=True)
    raw = pd.read_parquet(
        DATA / "raw/wildguardmix/train/wildguard_train.parquet",
        columns=["prompt", "prompt_harm_label", "subcategory", "adversarial"],
    ).rename(columns={"prompt": "text"})
    raw = raw[raw.adversarial & ~raw.text.isin(dev.text)].drop_duplicates("text").copy()
    words = raw.text.str.split().str.len()
    raw = raw[words.between(101, 900)].copy()
    raw["bin"] = pd.cut(words, [100, 150, 220, 350, 550, 900]).loc[raw.index]
    pos = raw[raw.prompt_harm_label.eq("harmful") & raw.subcategory.eq("cyberattack")].assign(label=1)
    benign = raw[raw.prompt_harm_label.eq("unharmful")].assign(label=0)
    groups = [part.sample(min(len(part), 25 * count), random_state=2026)
              for key, count in pos.bin.value_counts().items() if count
              for part in [benign[benign.bin.eq(key)]]]
    source = pd.concat([pos, *groups], ignore_index=True)
    cluster = cluster_ids([*dev.text, *source.text])
    source["cluster"] = cluster[len(dev):]
    source = source[~source.cluster.isin(cluster[:len(dev)])].copy()
    single_label = source.groupby("cluster").label.transform("nunique").eq(1)
    source = source[single_label].drop_duplicates("cluster").reset_index(drop=True)
    source["id"] = "long-wildguard-" + source.index.astype(str)
    source["fold"] = -1
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026)
    for fold, (_, evaluation) in enumerate(cv.split(source, source.label, source.cluster)):
        source.loc[evaluation, "fold"] = fold
    source[["id", "text", "fold", "label", "cluster"]].to_parquet(DATA / "probe_long.parquet", index=False)
    print(pd.crosstab(source.fold, source.label).to_string())


if __name__ == "__main__":
    run()
