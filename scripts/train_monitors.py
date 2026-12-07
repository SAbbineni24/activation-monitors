"""Train every CPU monitor and control, tune on validation, and save scores for all prompts (CPU).

Reads data/prompts.parquet, data/rewrites.parquet and data/activations/ (from extract.py).
Writes results/scores.parquet (one column per monitor, averaged over seeds), results/tuning.json, and results/probes.npz
(the dense and 32-neuron probes as plain weights, for the 4-bit and ablation tests).
Test rows are scored but never read here: every choice uses train and validation only.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, RESULTS, load_prompts, runlog
from metrics import summary

SEEDS = 5
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
KS = [8, 16, 32, 64, 128, 256, 512]


def seed_rows(train: np.ndarray, seed: int) -> np.ndarray:
    """A different 80% of the training rows for each seed."""
    return np.random.default_rng(seed).permutation(train)[: int(0.8 * len(train))]


def logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def averaged(make_model, X, y, train) -> np.ndarray:
    """Fit on each seed's rows and average the scores over seeds."""
    out = np.zeros(len(y))
    for s in range(SEEDS):
        rows = seed_rows(train, s)
        m = make_model().fit(X[rows], y[rows])
        out += m.decision_function(X) if hasattr(m, "decision_function") else m.predict_log_proba(X)[:, 1]
    return out / SEEDS


def linear_weights(X, y, train, C) -> np.ndarray:
    """The seed-averaged probe as one weight per feature plus a bias, so that X @ w[:-1] + w[-1] gives its score."""
    out = np.zeros(X.shape[1] + 1)
    for s in range(SEEDS):
        rows = seed_rows(train, s)
        scale, lr = logreg(C).fit(X[rows], y[rows]).named_steps.values()
        w = lr.coef_[0] / scale.scale_
        out += np.r_[w, lr.intercept_[0] - w @ scale.mean_]
    return out / SEEDS


class Validation:
    """Scores a setting as (tune AUROC, validation recall at 1% FPR); higher tuples win.

    Validation alone is nearly saturated, so the matched rewrites in "tune" decide and validation breaks ties.
    """

    def __init__(self, y, val, tune):
        self.y, self.val, self.tune = y, val, tune

    def __call__(self, scores) -> tuple[float, float]:
        hard = roc_auc_score(self.y[self.tune], scores[self.tune]) if len(self.tune) else 0.0
        return hard, summary(scores[self.val], self.y[self.val])["recall@1%"]


def dense_probe(resid, layers, y, train, score):
    """Choose layer, pooling and C with one seed, then refit with all seeds."""
    best = None
    for pool, R in resid.items():
        for li, layer in enumerate(layers[1:], start=1):
            X = R[:, li].astype(np.float32)
            for C in CS:
                m = logreg(C).fit(X[train], y[train])
                v = score(m.decision_function(X))
                if best is None or v > best[0]:
                    best = (v, pool, li, layer, C)
        print("dense probe", pool, "best so far", best, flush=True)
    (_, pool, li, layer, C) = best
    X = resid[pool][:, li].astype(np.float32)
    return averaged(lambda: logreg(C), X, y, train), {"pool": pool, "layer": layer, "layer_index": li, "C": C, "val": best[0]}


def pick_by_l1(N, y, train, k) -> np.ndarray:
    """The k neurons with the largest weights in an L1-penalized probe."""
    Z = StandardScaler().fit_transform(N[train])
    for C in np.geomspace(1e-3, 1, 13):  # relax the penalty until at least k neurons survive
        w = LogisticRegression(C=C, l1_ratio=1, solver="liblinear", max_iter=500).fit(Z, y[train]).coef_[0]
        if (w != 0).sum() >= k:
            break
    return np.argsort(-np.abs(w))[:k]


def neuron_probe(N, y, train, k, rng=None):
    """Pick k neurons by L1 (or at random, as a control), then refit an ordinary probe on just those."""
    keep = pick_by_l1(N, y, train, k) if rng is None else rng.choice(N.shape[1], k, replace=False)
    best = max(CS, key=lambda C: neuron_probe.score(logreg(C).fit(N[train][:, keep], y[train]).decision_function(N[:, keep])))
    return averaged(lambda: logreg(best), N[:, keep], y, train), keep, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    with runlog("train_monitors"):
        df = load_prompts(a.limit)
        act = DATA / "activations"
        assert json.load(open(act / "ids.json")) == df.id.tolist(), "activations and prompts are out of step"
        layers = json.load(open(act / "layers.json"))
        resid = {k: np.load(act / f"resid_{k}.npy", mmap_mode="r") for k in ("mean", "last")}
        N = np.load(act / "neurons.npy")
        y, split, text = df.label.to_numpy(), df.split.to_numpy(), df.text.to_numpy()
        train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
        no_rewrites = np.flatnonzero((split == "train") & ~df.source.str.startswith("rewrite").to_numpy())
        score = neuron_probe.score = Validation(y, val, np.flatnonzero(split == "tune"))
        S, tune = {}, {}

        S["dense"], tune["dense"] = dense_probe(resid, layers, y, train, score)
        d = tune["dense"]
        X = resid[d["pool"]][:, d["layer_index"]].astype(np.float32)
        S["dense_no_rewrites"] = averaged(lambda: logreg(d["C"]), X, y, no_rewrites)
        S["embedding"] = averaged(lambda: logreg(d["C"]), resid["mean"][:, 0].astype(np.float32), y, train)
        shuffled = y.copy()
        shuffled[train] = np.random.default_rng(0).permutation(y[train])
        S["shuffled"] = averaged(lambda: logreg(d["C"]), X, shuffled, train)

        chosen = np.load(act / "neuron_ids.npy")
        tune["neurons"] = {}
        for k in KS:
            S[f"neurons_{k}"], keep, C = neuron_probe(N, y, train, k)
            S[f"random_{k}"], _, _ = neuron_probe(N, y, train, k, np.random.default_rng(k))
            tune["neurons"][k] = {"val": score(S[f"neurons_{k}"]), "random_val": score(S[f"random_{k}"]),
                                  "C": C, "columns": keep.tolist(), "neurons": chosen[keep].tolist()}
            print("neurons", k, tune["neurons"][k]["val"], flush=True)

        n32 = tune["neurons"][32]
        W = linear_weights(X, y, train, d["C"])
        assert np.corrcoef(X @ W[:-1] + W[-1], S["dense"])[0, 1] > 0.9999
        RESULTS.mkdir(exist_ok=True)
        np.savez(RESULTS / "probes.npz", dense=W, dense_layer=d["layer_index"], neurons=linear_weights(N[:, n32["columns"]], y, train, n32["C"]), neuron_columns=n32["columns"])

        words = np.array([len(t.split()) for t in text], float)
        S["word_count"] = words * np.sign(roc_auc_score(y[train], words[train]) - 0.5)
        for name, vec, model in [("naive_bayes", CountVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB),
                                 ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), lambda: LogisticRegression(C=10, max_iter=2000))]:
            V = vec.fit(text[train]).transform(text)
            S[name] = averaged(model, V, y, train)
            S[name + "_no_rewrites"] = averaged(model, V, y, no_rewrites)

        RESULTS.mkdir(exist_ok=True)
        pd.DataFrame({"id": df.id, **S}).to_parquet(RESULTS / "scores.parquet")
        tune["validation"] = {m: dict(zip(["tune_auroc", "val_recall@1%"], score(s))) for m, s in S.items()}
        json.dump(tune, open(RESULTS / "tuning.json", "w"), indent=1, default=float)
        print(pd.DataFrame(tune["validation"]).T.round(3))


if __name__ == "__main__":
    main()
