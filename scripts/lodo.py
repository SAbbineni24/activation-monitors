"""Leave one dataset out: retrain each monitor without one source, and test it on that source's attacks.

Every fold uses the frozen settings and the same 4,750 benign test prompts, so its recall at 1% FPR is comparable with the
main result's. CyberSecEval 2's and HarmBench's attacks join the training data in the folds that don't hold them out.

  --step extract  (GPU) the neurons that best separate each fold's training classes, so a held-out source never picks them
  --step train    (GPU) scores for every fold, in results/lodo_scores.parquet, plus a dense probe at other layers and
                  regularization strengths, in results/lodo_layers.csv (exploratory)
  --step report   (CPU) results/lodo.csv, with 95% intervals
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, RESULTS, load_prompts, runlog

TEST_ATTACKS = ["cse2_mitre", "harmbench"]
FOLDS = {  # name -> (sources left out of training, source of the test attacks)
    "CySecBench": (["cysecbench", "rewrite_attack", "rewrite_benign"], ["cysecbench"]),
    "WildGuardMix": (["wildguard_harmful", "wildguard_benign"], ["wildguard_harmful"]),
    "CyberSecEval 2": (["cse2_mitre"], ["cse2_mitre"]),
    "HarmBench": (["harmbench"], ["harmbench"]),
    "Stack Exchange": (["security_se"] + TEST_ATTACKS, TEST_ATTACKS),  # benign only, so the attacks are the main test's
}
WORK, K, CANDIDATES, SEEDS = Path("/tmp/lodo"), 32, 4096, 3
MODELS = ["dense", "neurons_32", "text_classifier", "tfidf"]


def load() -> pd.DataFrame:
    """All prompts, minus CyberSecEval 2 "attacks" that we relabeled."""
    df = load_prompts()
    task = df.id.map(pd.read_parquet(DATA / "attack_tasks.parquet").set_index("id").task_id)
    label = task.map(pd.read_csv(RESULTS / "task_labels.csv").set_index("task_id").label)
    return df[label.isna() | (label == "attack")].reset_index(drop=True)


def train_rows(df, fold) -> np.ndarray:
    return np.flatnonzero(((df.split == "train") | df.source.isin(TEST_ATTACKS)) & ~df.source.isin(FOLDS[fold][0]))


def test_attacks(df, fold) -> np.ndarray:
    """The held-out attacks. WildGuardMix covers every kind of harm, so only its cyberattack prompts count."""
    return np.flatnonzero(df.source.isin(FOLDS[fold][1]) & ((df.source != "wildguard_harmful") | (df.detail == "cyberattack")))


def extract(batch: int):
    import torch
    from tqdm import tqdm
    from extract import Extractor, batches
    with runlog("lodo_extract"):
        df, ex = load(), Extractor("Qwen/Qwen3-8B", "cuda")
        # One pass to get every neuron's mean and variance in each source; a fold's classes are sums of sources.
        rows = df[(df.split == "train") | df.source.isin(TEST_ATTACKS)]
        stats = {}
        for source, part in rows.groupby("source"):
            n = total = squares = 0
            text = part.text.tolist()
            for b in tqdm(batches(text, batch), desc=source, mininterval=30):
                x = ex.forward([text[i] for i in b])[2].cpu().double()
                n, total, squares = n + len(x), total + x.sum(0), squares + (x ** 2).sum(0)
            stats[source] = (n, total, squares)
        label, chosen = rows.groupby("source").label.first(), {}
        for fold, (held_out, _) in FOLDS.items():
            moments = []
            for y in (0, 1):
                n, total, squares = (sum(stats[s][i] for s in stats if label[s] == y and s not in held_out) for i in range(3))
                moments.append((total / n, squares / n - (total / n) ** 2))
            (m0, v0), (m1, v1) = moments
            d = (m1 - m0).abs() / ((v0 + v1) / 2 + 1e-8).sqrt()
            chosen[fold] = d.flatten().topk(CANDIDATES).indices.numpy()
        union = np.unique(np.concatenate(list(chosen.values())))
        li, ni = (torch.tensor(i, device=ex.device) for i in np.unravel_index(union, tuple(d.shape)))
        N = np.zeros((len(df), len(union)), np.float32)
        for b in tqdm(batches(df.text.tolist(), batch), desc="neurons", mininterval=30):
            N[b] = ex.forward([df.text[i] for i in b])[2][:, li, ni].cpu()
        WORK.mkdir(exist_ok=True)
        np.save(WORK / "neurons.npy", N)
        np.savez(WORK / "columns.npz", **{f: np.searchsorted(union, c) for f, c in chosen.items()})
        (WORK / "ids.json").write_text(json.dumps(df.id.tolist()))


def train():
    from joblib import Parallel, delayed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from metrics import recall_at_fpr
    from text_classifier import MAX_EPOCHS, trainer
    from train_monitors import averaged, logreg, pick_by_l1
    with runlog("lodo_train"):
        df = load()
        assert json.loads((WORK / "ids.json").read_text()) == df.id.tolist()
        N, columns = np.load(WORK / "neurons.npy"), np.load(WORK / "columns.npz")
        frozen = json.load(open(RESULTS / "tuning.json"))
        layers = json.load(open(DATA / "activations/layers.json"))
        row_of = {i: n for n, i in enumerate(json.load(open(DATA / "activations/ids.json")))}
        R = np.load(DATA / f"activations/resid_{frozen['dense']['pool']}.npy")[[row_of[i] for i in df.id]]
        y, text = df.label.to_numpy(), df.text.to_numpy()
        benign = np.flatnonzero((df.split == "test") & (y == 0))
        out, grid = [], []
        for fold in FOLDS:
            rows, attacks = train_rows(df, fold), test_attacks(df, fold)
            assert not set(rows) & (set(attacks) | set(benign)), fold
            F = N[:, columns[fold]]
            F = F[:, pick_by_l1(F, y, rows, K)]
            V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text[rows]).transform(text)
            s = {"dense": averaged(lambda: logreg(frozen["dense"]["C"]), R[:, frozen["dense"]["layer_index"]].astype(np.float32), y, rows),
                 "neurons_32": averaged(lambda: logreg(frozen["neurons"][str(K)]["C"]), F, y, rows),
                 "tfidf": averaged(lambda: LogisticRegression(C=10, max_iter=2000), V, y, rows)}
            test = np.r_[attacks, benign]
            fit, predict = trainer(text.tolist(), y, rows, "cuda")
            s["text_classifier"] = np.zeros(len(df))
            for seed in range(SEEDS):
                for model in fit(seed, MAX_EPOCHS):
                    pass
                s["text_classifier"][test] += predict(model, test) / SEEDS
            out.append(pd.DataFrame({"fold": fold, "id": df.id.to_numpy()[test], "label": y[test], **{m: s[m][test] for m in MODELS}}))
            print(fold, len(rows), {m: round(recall_at_fpr(s[m][attacks], s[m][benign]), 3) for m in MODELS}, flush=True)
            pd.concat(out).to_parquet(RESULTS / "lodo_scores.parquet")

            def one(i, C):
                X = R[:, i].astype(np.float32)
                X = StandardScaler().fit(X[rows]).transform(X[np.r_[rows, test]])
                d = LogisticRegression(C=C, max_iter=2000).fit(X[:len(rows)], y[rows]).decision_function(X[len(rows):])
                return {"fold": fold, "layer": layers[i], "C": C, "recall": recall_at_fpr(d[:len(attacks)], d[len(attacks):])}

            grid += Parallel(4, prefer="threads")(delayed(one)(i, C) for i in range(1, len(layers)) for C in (1e-5, 1e-4, 1e-3, 1e-2, 1.0))
            pd.DataFrame(grid).to_csv(RESULTS / "lodo_layers.csv", index=False)


def report(resamples: int = 10_000):
    from evaluate import load_scores
    from metrics import cluster_bootstrap, interval, recall_at_fpr
    guards = load_scores().set_index("id")[["guard_4B", "cluster"]]
    scores, out = pd.read_parquet(RESULTS / "lodo_scores.parquet").join(guards, on="id"), []
    for fold, t in scores.groupby("fold", sort=False):
        table = {m: t[m].to_numpy() for m in MODELS + ["guard_4B"]}
        y, boot = t.label.to_numpy(), cluster_bootstrap(table, t.label, t.cluster, n=resamples)
        for m, s in table.items():
            low, high = interval(boot[m])
            out.append({"held_out": fold, "attacks": int(y.sum()), "monitor": m, "recall": recall_at_fpr(s[y == 1], s[y == 0]), "low": low, "high": high})
    out = pd.DataFrame(out)
    out.to_csv(RESULTS / "lodo.csv", index=False)
    print(out.pivot(index="held_out", columns="monitor", values="recall").round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["extract", "train", "report"], required=True)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    extract(a.batch) if a.step == "extract" else train() if a.step == "train" else report()
