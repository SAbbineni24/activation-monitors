"""Check holdout_score.py against cached activations on training and validation prompts (CPU).

  python holdout_verify.py make    data/holdout/verify.parquet: 50 train and validation prompts, plus 10 long training ones
  python holdout_verify.py check   compare data/holdout/verify_{probe,guard}.parquet with the cache

Passes if every score is within 10% of a standard deviation of the cached one and correlates above 0.999.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import DATA, RESULTS

HOLDOUT = DATA / "holdout"


def make():
    dev = pd.concat([pd.read_parquet(DATA / f, columns=["id", "text", "label", "split"], filters=[("split", "in", ["train", "val"])])
                     for f in ("prompts.parquet", "rewrites.parquet")])
    dev = pd.concat([g.sample(n, random_state=0) for (_, g), n in zip(dev.groupby(["split", "label"]), (13, 12, 13, 12))])
    long = pd.read_parquet(DATA / "probe_long.parquet", columns=["id", "text", "label"])
    tokens = pd.Series(*(np.load(DATA / "probe_long_activations.npz")[k] for k in ("lengths", "ids")))
    long = long[long.id.isin(tokens.sort_values().index[-5:]) | long.id.isin(tokens.sample(5, random_state=0).index)].assign(split="long")
    pd.concat([dev, long])[["id", "split", "text"]].to_parquet(HOLDOUT / "verify.parquet", index=False)


def check():
    got = pd.read_parquet(HOLDOUT / "verify_probe.parquet").set_index("id")
    spec = json.loads((RESULTS / "holdout/weights.json").read_text())
    W = {n: (np.array(p["weights"]), p["bias"]) for n, p in spec["probes"].items()}
    score = lambda X, n: X.astype(np.float64) @ W[n][0] + W[n][1]
    dev, long = got[~got.index.str.startswith("long")], got[got.index.str.startswith("long")]
    cache, layers = DATA / "activations", json.loads((DATA / "activations/layers.json").read_text())
    rows = pd.Index(json.loads((cache / "ids.json").read_text())).get_indexer(dev.index)
    assert (rows >= 0).all()
    pairs, sparse = {}, [n for n in W if n.startswith("sparse")]
    for name, r in spec["readout"].items():
        pairs[name] = dev[name], score(np.load(cache / f"resid_{r['pool']}.npy", mmap_mode="r")[rows, layers.index(r["layer"])], name)
    N = np.load(cache / "neurons.npy", mmap_mode="r")[np.ix_(rows, np.load(RESULTS / "probes.npz")["neuron_columns"])]
    signals = np.load(DATA / "probe_long_activations.npz")
    at = pd.Index(signals["ids"].astype(str)).get_indexer(long.index)
    assert (long.tokens.to_numpy() == signals["lengths"][at]).all()
    for n in sparse:
        pairs[n] = dev[n], score(N, n)
        pairs[n + " long, full"] = long[n], score(signals["full"][at], n)
        pairs[n + " long, first 512"] = long[n + "_512"], score(signals["capped"][at], n)
    odds = lambda g: g.unsafe - np.logaddexp(g.safe, g.controversial)
    old = pd.read_parquet(RESULTS / "guard_4B.parquet").set_index("id").loc[dev.index]
    pairs["guard_4B"] = odds(pd.read_parquet(HOLDOUT / "verify_guard.parquet").set_index("id").loc[dev.index]), odds(old)
    table = pd.DataFrame({k: {"rows": len(a), "correlation": np.corrcoef(a, b)[0, 1],
                              "largest_gap_in_sd": np.abs(np.asarray(a) - np.asarray(b)).max() / np.std(b)} for k, (a, b) in pairs.items()}).T
    table["pass"] = (table.correlation > 0.999) & (table.largest_gap_in_sd < 0.1)
    table.round(5).to_csv(RESULTS / "holdout/verify.csv")
    print(table.to_string())
    sys.exit(not table["pass"].all())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
