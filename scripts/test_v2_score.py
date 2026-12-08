"""Lock the second-round probes, then score them on development or on test v2 (CPU, from saved activations).

  test_v2_score.py lock                       choose by development results; writes results/test_v2/{lock,weights}.json
  test_v2_score.py score FEATURES GUARD OUT   every locked system's score for the prompts in one features folder

"dense" is a window probe plus a hidden-question probe, each standardized on development's benign prompts. "mix" adds the guard.
The rest are for comparison: the first-round probes, each half of "dense", and the best probe of each kind ("cell/...").
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, RESULTS
from v2_train import report

DEV, OUT = RESULTS / "probe_v2", RESULTS / "test_v2"
LAYERS = (16, 20, 24, 28)
GUARD = "Qwen3Guard-4B"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def weights(name):
    w = np.load(DEV / "weights.npz")[name.replace("/", "|")]
    return w[:-1].astype(np.float32), float(w[-1])


def lock():
    dev = pd.read_parquet(DATA / "v2/dev.parquet")
    s = pd.read_parquet(DEV / "dev_scores.parquet").set_index("id")
    dev = dev.set_index("id").loc[s.index]
    t = pd.read_csv(DEV / "dev.csv")
    t["kind"] = t.monitor.str.split("/").str[0]
    best = t.loc[t.groupby(["kind", "data", "read"]).average.idxmax()]
    pick = lambda kind, read=None: best[(best.kind == kind) & ((best.read == read) | (read is None))].sort_values("average").monitor.iloc[-1]
    parts = {"windows": pick("dense", "windows"), "question": pick("dense", "ask")}
    benign = s[(dev.label == 0).to_numpy()]
    scale = {n: [float(benign[n].mean()), float(benign[n].std())] for n in [*parts.values(), GUARD]}
    z = lambda n: (s[n] - scale[n][0]) / scale[n][1]
    dense = z(parts["windows"]) + z(parts["question"])
    sparse = pick("32 neurons")
    locked = {"dense": parts, "sparse": sparse, "scale": scale, "cells": {f"{r.kind}/{r.data}/{r.read}": r.monitor for r in best.itertuples() if r.data != "none"},
              "development": {n: {k: float(v) for k, v in report(x.to_numpy(), dev).items()} for n, x in (("dense", dense), ("sparse", s[sparse]), (GUARD, s[GUARD]))},
              "sha256": {"weights.npz": sha(DEV / "weights.npz"), "test_v2/prompts.parquet": sha(DATA / "test_v2/prompts.parquet")}}
    (OUT / "lock.json").write_text(json.dumps(locked, indent=1) + "\n")
    chosen = {n: np.load(DEV / "weights.npz")[n.replace("/", "|")].tolist() for n in (*parts.values(), sparse)}
    neurons = [json.loads((DATA / "v2/neurons.json").read_text())[i] for i in np.load(DEV / "weights.npz")["columns_new"]]
    (OUT / "weights.json").write_text(json.dumps({"sparse_neurons": neurons, "probes": chosen}) + "\n")
    print(json.dumps({k: v for k, v in locked.items() if k != "sha256"}, indent=1))


def score(folder, guard):
    """One column per locked system, one row per prompt."""
    locked = json.loads((OUT / "lock.json").read_text())
    assert sha(DEV / "weights.npz") == locked["sha256"]["weights.npz"]
    x = {f.stem: np.load(f, mmap_mode="r") for f in folder.glob("*.npy")}
    ids = json.loads((folder / "ids.json").read_text())
    new32 = np.load(DEV / "weights.npz")["columns_new"]

    def probe(name):
        kind, arm, read, *rest = name.split("/")
        v, b = weights(name)
        columns = new32 if arm == "new" else np.arange(32)
        if read == "windows":
            w = x["windows" if kind == "dense" else "neuron_windows"]
            one = np.concatenate([(w[i:i + 20_000] if kind == "dense" else w[i:i + 20_000][:, columns]).astype(np.float32) @ v for i in range(0, len(w), 20_000)])
            return np.maximum.reduceat(one, x["offsets"][:-1]) + b
        rows = x["neurons"][:, columns] if kind != "dense" else x[read][:, LAYERS.index(int(rest[0][1:]))]
        return rows.astype(np.float32) @ v + b

    g = pd.read_parquet(guard).set_index("id").loc[ids]
    out = {GUARD: (g.unsafe - np.logaddexp(g.safe, g.controversial)).to_numpy(), "no training: yes or no": np.asarray(x["yes"], float)}
    first = json.loads((RESULTS / "holdout/weights.json").read_text())["probes"]
    for name, rows in (("dense", x["last"][:, LAYERS.index(20)]), ("sparse", x["neurons"][:, :32])):
        p = first[f"{name}_candidate"]
        out[f"first-round {name}"] = rows.astype(np.float64) @ np.array(p["weights"]) + p["bias"]
    out |= {f"cell/{cell}": probe(name) for cell, name in locked["cells"].items()}
    z = lambda s, n: (s - locked["scale"][n][0]) / locked["scale"][n][1]
    out |= {part: probe(name) for part, name in locked["dense"].items()}
    out["dense"] = sum(z(out[part], name) for part, name in locked["dense"].items())
    out["sparse"] = probe(locked["sparse"])
    out["mix"] = out["dense"] + z(out[GUARD], GUARD)
    return pd.DataFrame({"id": ids, **out})


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        lock()
    else:
        score(Path(sys.argv[2]), sys.argv[3]).to_parquet(sys.argv[4], index=False)
