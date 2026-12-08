"""Lock the third-round probes, then score them (CPU, from saved activations). The rules are in docs/test-v3.md.

  test_v3_score.py lock       choose by development results; writes results/test_v3/{lock,weights}.json
  test_v3_score.py score X    score one of SETS

"dense" adds up two probes, each standardized on development's harmless prompts. "mix" adds the guard. The earlier rounds' probes are
exactly as they were locked.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, RESULTS
from v3_train import GUARD, harmless_kinds, safe_threshold

OUT, LAYERS = RESULTS / "test_v3", (16, 20, 24, 28)
SETS = {  # name: (activations, guard outputs, where the scores go)
    "dev2": (DATA / "v2/features/dev", DATA / "v2/features/dev_guard.parquet", DATA / "v3/scores_dev2.parquet"),
    "dev3": (DATA / "v3/features/dev", DATA / "v3/features/dev_guard.parquet", DATA / "v3/scores_dev3.parquet"),
    "test_v3": (DATA / "test_v3/features", DATA / "test_v3/guard.parquet", OUT / "scores/test_v3.parquet"),
    "test_v2": (DATA / "test_v2/features", DATA / "test_v2/guard.parquet", OUT / "scores/test_v2.parquet"),
    "holdout": (DATA / "holdout_v2/features", DATA / "holdout_v2/guard.parquet", OUT / "scores/holdout.parquet")}
WEIGHTS = {2: RESULTS / "probe_v2/weights.npz", 3: RESULTS / "probe_v3/weights.npz"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score(name, locked):
    """One column per system, one row per prompt."""
    folder, guard, _ = SETS[name]
    assert all(sha(WEIGHTS[r]) == locked["sha256"][f"probe_v{r}/weights.npz"] for r in WEIGHTS)
    saved = {r: np.load(f) for r, f in WEIGHTS.items()}
    x = {f.stem: np.load(f, mmap_mode="r") for f in folder.glob("*.npy")}
    ids = json.loads((folder / "ids.json").read_text())
    columns = saved[3]["columns_new"] if x["neuron_windows"].shape[1] > 32 else np.arange(32)  # development's new prompts saved only the 32

    def probe(r, monitor):
        w = saved[r][monitor.replace("/", "|")]
        v, b = w[:-1].astype(np.float32), float(w[-1])
        layer = re.search(r"/L(\d+)/", monitor)
        if layer:
            pick = lambda read: np.asarray(x[read][:, LAYERS.index(int(layer[1]))], np.float32)
            return (pick("ask") - (pick("ab") if "/change/" in monitor else 0)) @ v + b
        sparse = "neurons" in monitor
        rows, size = x["neuron_windows" if sparse else "windows"], 20_000
        one = [(rows[i:i + size][:, columns] if sparse else rows[i:i + size]).astype(np.float32) @ v for i in range(0, len(rows), size)]
        return np.maximum.reduceat(np.concatenate(one), x["offsets"][:-1]) + b

    def total(r, parts, scale):
        return sum((probe(r, n) - scale[n][0]) / scale[n][1] for n in parts)

    g = pd.read_parquet(guard).set_index("id").loc[ids]
    g = (g.unsafe - np.logaddexp(g.safe, g.controversial)).to_numpy()
    first = json.loads((RESULTS / "holdout/weights.json").read_text())["probes"]["dense_candidate"]
    second, scale = json.loads((RESULTS / "test_v2/lock.json").read_text()), locked["scale"]
    out = {"dense": total(3, locked["dense"], scale), "sparse": probe(3, locked["sparse"]), GUARD: g}
    out |= {"mix": out["dense"] + (g - scale[GUARD][0]) / scale[GUARD][1], "windows": probe(3, locked["dense"][1]), "question": probe(3, locked["dense"][0]),
            "second-round dense": total(2, second["dense"].values(), second["scale"]), "second-round sparse": probe(2, second["sparse"]),
            "first-round dense": x["last"][:, LAYERS.index(20)].astype(np.float64) @ np.array(first["weights"]) + first["bias"], "no training: yes or no": np.asarray(x["yes"], float)}
    return pd.DataFrame({"id": ids, **out})


def lock():
    t = pd.read_csv(RESULTS / "probe_v3/dev.csv")
    s = pd.read_parquet(RESULTS / "probe_v3/dev_scores.parquet").set_index("id")
    dev = pd.concat([pd.read_parquet(DATA / f"v{r}/dev.parquet", columns=["id", "source", "label"]) for r in (2, 3)]).set_index("id").loc[s.index]
    new = t[t.data.isin(["r2", "r3", "r3 even"])]
    best = lambda rows: rows.sort_values("recall").iloc[-1]
    dense, sparse = best(new[new["read"] != "32 neurons"]), best(new[new["read"] == "32 neurons"])
    parts, benign = json.loads(dense.parts), s[(dev.label == 0).to_numpy()]
    locked = {"dense": parts, "sparse": sparse.monitor, "scale": {n: [float(benign[n].mean()), float(benign[n].std(ddof=0))] for n in [*parts, GUARD]},
              "sha256": {**{f"probe_v{r}/weights.npz": sha(f) for r, f in WEIGHTS.items()}, "test_v3/prompts.parquet": sha(DATA / "test_v3/prompts.parquet")}}
    cpu = pd.concat([score(d, locked) for d in ("dev2", "dev3")]).set_index("id").loc[s.index]
    for ours, theirs in (("dense", dense.monitor), ("sparse", sparse.monitor), (GUARD, GUARD)):
        gap = (cpu[ours] - s[theirs]).abs().max()
        print(f"{ours}: largest difference from the GPU's score {gap:.5f}")
        assert gap < .05
    kinds = harmless_kinds(dev)
    locked["thresholds"] = {n: safe_threshold(cpu[n].to_numpy(), kinds) for n in cpu}
    (OUT / "lock.json").write_text(json.dumps(locked, indent=1) + "\n")
    w = np.load(WEIGHTS[3])
    neurons = [json.loads((DATA / "v2/neurons.json").read_text())[i] for i in w["columns_new"]]
    (OUT / "weights.json").write_text(json.dumps({"sparse_neurons": neurons, "probes": {n: w[n.replace("/", "|")].tolist() for n in (*parts, sparse.monitor)}}) + "\n")
    print(json.dumps(locked, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        lock()
    else:
        to = SETS[sys.argv[2]][2]
        to.parent.mkdir(parents=True, exist_ok=True)
        score(sys.argv[2], json.loads((OUT / "lock.json").read_text())).to_parquet(to, index=False)
