"""Score probe ideas on sources they didn't train on (CPU, 20 seconds). Use this to choose between ideas, not the test set.

Each check trains on some of the training sources and reports recall at 1% FPR on another:
  new attacks   CySecBench vs. Security Stack Exchange, with no CySecBench prompts or rewrites of them in training
  new harmless  the same prompts, with no Stack Exchange in training
  new both      the same prompts, trained on WildGuardMix alone
  wildguard     WildGuardMix's cyberattack prompts vs. its benign ones, with no WildGuardMix in training
It never reads test rows. Expect about 5 points of noise. Neuron probes look a little better than they should, because the
4,096 candidate neurons were picked using all the training sources.

To try an idea, add it to PROBES: a function that takes a mask of training rows and returns a score for every row.
"""
import json

import numpy as np
import pandas as pd

from common import DATA, load_prompts
from metrics import recall_at_fpr
from train_monitors import logreg, pick_by_l1

ACT = DATA / "activations"
df = load_prompts()
assert json.load(open(ACT / "ids.json")) == df.id.tolist(), "activations and prompts are out of step"
rows = np.flatnonzero(df.split.isin(["train", "val"]))
df = df.iloc[rows].reset_index(drop=True)
y, train, val = df.label.to_numpy(), (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
wildguard, stack = df.source.str.startswith("wildguard").to_numpy(), (df.source == "security_se").to_numpy()
cyber = ((df.label == 0) | (df.detail == "cyberattack")).to_numpy()
CHECKS = {  # name -> (training rows, rows to score)
    "new attacks": (train & (wildguard | stack), val),
    "new harmless": (train & ~stack, val),
    "new both": (train & wildguard, val),
    "wildguard": (train & ~wildguard, train & wildguard & cyber),
}

LAYERS = json.load(open(ACT / "layers.json"))
neurons = np.load(ACT / "neurons.npy")[rows]


def resid(pool: str, layer: int) -> np.ndarray:
    """Residual stream at one layer. pool: "mean" over the prompt, or "last" token before the model would answer."""
    return np.load(ACT / f"resid_{pool}.npy", mmap_mode="r")[rows, LAYERS.index(layer)].astype(np.float32)


def fit(X, t, C) -> np.ndarray:
    return logreg(C).fit(X[t], y[t]).decision_function(X)


def neuron_probe(t, k, C) -> np.ndarray:
    return fit(neurons[:, pick_by_l1(neurons, y, np.flatnonzero(t), k)], t, C)


def together(t, *scores) -> np.ndarray:
    """Add scores after putting them on the same scale."""
    return sum((s - s[t].mean()) / s[t].std() for s in scores)


PROBES = {
    "dense (frozen)": lambda t: fit(resid("mean", 16), t, 1.0),
    "dense, last token": lambda t: fit(resid("last", 20), t, 1e-4),
    "32 neurons (frozen)": lambda t: neuron_probe(t, 32, 10),
    "32 neurons, C=0.001": lambda t: neuron_probe(t, 32, 1e-3),
    "both new ones": lambda t: together(t, neuron_probe(t, 32, 1e-3), fit(resid("last", 20), t, 1e-4)),
}

if __name__ == "__main__":
    np.random.seed(0)  # picking neurons is slightly random
    out = pd.DataFrame({name: {check: recall_at_fpr(s[r & (y == 1)], s[r & (y == 0)])
                               for check, (t, r) in CHECKS.items() for s in [probe(t)]} for name, probe in PROBES.items()}).T
    print((100 * out.assign(average=out.mean(axis=1))).round(0).astype(int).to_string())
