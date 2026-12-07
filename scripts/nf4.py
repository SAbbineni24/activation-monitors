"""Score every prompt with the saved probes on normal and 4-bit (NF4) Qwen3-8B activations (CPU, on the worker).

The activation files are several GB, so this runs next to them and saves only what later steps need:
  results/nf4_scores.parquet   dense and neurons_32 on both versions of the model
  results/neurons32.npz        the 32 chosen neurons' activations, for the ablation check
"""
import json

import numpy as np
import pandas as pd

from common import DATA, RESULTS, runlog


def main():
    with runlog("nf4"):
        probes = np.load(RESULTS / "probes.npz")
        columns, layer = probes["neuron_columns"], int(probes["dense_layer"])
        pool = json.load(open(RESULTS / "tuning.json"))["dense"]["pool"]
        out = {}
        for suffix, folder in [("", "activations"), ("_nf4", "activations_nf4")]:
            act = DATA / folder
            X = np.load(act / f"resid_{pool}.npy")[:, layer].astype(np.float32)
            N = np.load(act / "neurons.npy")[:, columns]
            out["id"] = json.load(open(act / "ids.json"))
            out["dense" + suffix] = X @ probes["dense"][:-1] + probes["dense"][-1]
            out["neurons_32" + suffix] = N @ probes["neurons"][:-1] + probes["neurons"][-1]
            if not suffix:
                np.savez_compressed(RESULTS / "neurons32.npz", activations=N, neurons=np.load(act / "neuron_ids.npy")[columns])
        df = pd.DataFrame(out)
        saved = df[["id"]].merge(pd.read_parquet(RESULTS / "scores.parquet"), on="id")
        for m in ("dense", "neurons_32"):  # the saved weights must reproduce the scores from training
            assert np.corrcoef(df[m], saved[m])[0, 1] > 0.9999, m
        df.to_parquet(RESULTS / "nf4_scores.parquet")


if __name__ == "__main__":
    main()
