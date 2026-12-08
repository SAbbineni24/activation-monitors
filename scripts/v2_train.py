"""Train the second-round probes and compare them on development sources (GPU). Never reads a test prompt.

Three sets of training labels:
  old         the original 10,888 prompts and labels
  relabeled   the same prompts, with the policy model's labels
  new         all 28,735 prompts, with the policy model's labels
Five ways to read a prompt, all from layer 20 unless noted:
  mean, last  the average over the prompt; the last token before the answer (the current dense probe)
  windows     every 16-token stretch, scored by its most suspicious one, and trained that way
  ask, ab     the last token after a hidden yes/no question; after one with no topic, as a control
The 32-neuron probes use the frozen 32 (old, relabeled) or 32 chosen from the new labels (new), read as mean or windows.

Every monitor gets one threshold, which flags 1% of all development benign prompts. `average` is its mean recall over the three
attack sources no probe trains on. Writes dev.csv, dev_scores.parquet, weights.npz and teacher.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from common import runlog
from metrics import recall_at_fpr, threshold_at_fpr
from v2_extract import LAYERS

ATTACKS = ["redcode", "wildguard_jailbreak", "alert_cyber"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CS, PENALTIES = (1e-5, 1e-4, 1e-3, 1e-2), (1.0, 0.1, 0.01, 0.001)


class Features:
    def __init__(self, folder):
        self.ids = json.loads((folder / "ids.json").read_text())
        self.x = {f.stem: np.load(f) for f in folder.glob("*.npy")}

    def pooled(self, name, layer=None, columns=None):
        x = self.x[name][:, LAYERS.index(layer)] if layer else self.x[name][:, columns]
        return torch.tensor(np.asarray(x, np.float32), device=DEVICE)

    def windows(self, name, rows, columns=None):
        """(every window of these prompts, the position in `rows` each belongs to)"""
        o = self.x["offsets"]
        at = np.concatenate([np.arange(o[r], o[r + 1]) for r in rows])
        x = self.x[name]
        owner = np.repeat(np.arange(len(rows)), np.diff(o)[rows])
        return torch.tensor(x[at] if columns is None else x[np.ix_(at, columns)], device=DEVICE), torch.tensor(owner, device=DEVICE)


def balance(y):
    """Weights that give each class half the total and average 1."""
    return torch.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))


def moments(x, chunk=50_000):
    total = sum(c.double().sum(0) for c in x.split(chunk))
    square = sum((c.double() ** 2).sum(0) for c in x.split(chunk))
    mean = total / len(x)
    return mean.float(), (square / len(x) - mean ** 2).clamp(min=1e-12).sqrt().float()


def fit_pooled(x, y, C, k=None):
    """Logistic regression on standardized features, with scikit-learn's meaning of C. Returns (weights, bias) for raw features."""
    mean, sd = moments(x)
    z, k = (x - mean) / sd, balance(y) if k is None else k
    w = torch.zeros(x.shape[1] + 1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def closure():
        opt.zero_grad()
        loss = (k * F.binary_cross_entropy_with_logits(z @ w[:-1] + w[-1], y, reduction="none")).mean() + (w[:-1] ** 2).sum() / (2 * C * len(y))
        loss.backward()
        return loss

    opt.step(closure)
    v = w.detach()[:-1] / sd
    return v, w.detach()[-1] - v @ mean


def segment_max(s, owner, n):
    return torch.full((n,), -torch.inf, device=s.device).scatter_reduce(0, owner, s, "amax")


def soft_max(s, owner, n):
    """Each prompt's window scores averaged with softmax weights: close to its highest, but every window gets some gradient."""
    top = segment_max(s.detach(), owner, n)
    e = torch.exp(s - top[owner])
    return torch.zeros(n, device=s.device).index_add(0, owner, e * s) / torch.zeros(n, device=s.device).index_add(0, owner, e)


def fit_windows(x, owner, y, penalty, steps=400, chunk=50_000, k=None):
    """A linear score for every window, trained so each prompt's most suspicious window matches its label."""
    mean, sd = moments(x)
    k, w = balance(y) if k is None else k, torch.zeros(x.shape[1] + 1, device=x.device)
    w.grad = torch.zeros_like(w)
    opt = torch.optim.Adam([w], lr=3e-3 if x.shape[1] > 1000 else 3e-2)  # 32 neurons need larger weights
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        z = lambda c: (c.float() - mean) / sd
        s = torch.cat([z(c) @ w[:-1] for c in x.split(chunk)]).add(w[-1]).requires_grad_()
        loss = (k * F.binary_cross_entropy_with_logits(soft_max(s, owner, len(y)), y, reduction="none")).mean()
        g, = torch.autograd.grad(loss, s)
        w.grad[:-1] = sum(z(c).T @ h for c, h in zip(x.split(chunk), g.split(chunk))) + penalty * w[:-1]
        w.grad[-1] = g.sum()
        opt.step()
        schedule.step()
    v = w[:-1] / sd
    return v, w[-1] - v @ mean, loss.item()


def score_windows(x, owner, n, v, b, chunk=50_000):
    return segment_max(torch.cat([c.float() @ v for c in x.split(chunk)]) + b, owner, n)


def pick_32(x, y):
    """The 32 largest weights of an L1 probe, as in train_monitors.pick_by_l1, on a balanced sample of at most 12,000."""
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:6000] for c in (0, 1)])
    z = x[rows]
    z = (z - z.mean(0)) / (z.std(0) + 1e-6)
    np.random.seed(0)
    for C in np.geomspace(1e-3, 1, 13):
        w = LogisticRegression(C=C, l1_ratio=1, solver="liblinear", max_iter=500, class_weight="balanced").fit(z, y[rows]).coef_[0]
        if (w != 0).sum() >= 32:
            break
    return np.argsort(-np.abs(w))[:32]


def report(scores, dev):
    benign = scores[(dev.label == 0).to_numpy()]
    cut = threshold_at_fpr(benign)
    out = {s: recall_at_fpr(scores[(dev.source == s).to_numpy()], benign) for s in [*ATTACKS, "cysecbench_val"]}
    out |= {"fpr_" + s: (scores[(dev.source == s).to_numpy()] > cut).mean() for s in dev[dev.label == 0].source.unique()}
    return {"average": np.mean([out[s] for s in ATTACKS]), **out}


def main():
    p = argparse.ArgumentParser()
    for name in ("--data", "--features", "--out"):
        p.add_argument(name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with runlog("v2_train"):
        tr, dv = Features(a.features / "train"), Features(a.features / "dev")
        labels = pd.read_parquet(a.data / "labels.parquet").set_index("id").label
        train, dev = (pd.read_parquet(a.data / f"{s}.parquet").set_index("id").loc[f.ids].reset_index() for s, f in (("train", tr), ("dev", dv)))
        pd.crosstab(dev.source, dev.id.map(labels)).to_csv(a.out / "teacher.csv")
        taught = train.id.map(labels).map({"attack": 1.0, "ok": 0.0})
        taught = taught.mask(train.source.isin(["security_se", "security_posts"]) & (taught == 1))  # a real forum question: trust neither label
        arms = {"old": train.old_label, "relabeled": taught.where(train.old_label.notna()), "new": taught}
        table, scores, weights, every = [], {}, {}, np.arange(len(dev))

        def keep(name, s, w=None, **info):
            s = s.cpu().numpy().astype(float) if torch.is_tensor(s) else np.asarray(s, float)
            table.append({"monitor": name, **info, **report(s, dev)})
            scores[name] = s
            if w is not None:
                weights[name] = np.r_[w[0].cpu().numpy(), float(w[1])]
            pd.DataFrame(table).to_csv(a.out / "dev.csv", index=False)
            print(name, {k: round(v, 3) for k, v in list(table[-1].items()) if isinstance(v, float) and not k.startswith("fpr")}, flush=True)

        keep("no training: yes or no", dv.x["yes"][:], data="none", read="ask")
        guard = a.features / "dev_guard.parquet"
        if guard.exists():
            g = pd.read_parquet(guard).set_index("id").loc[dev.id]
            keep("Qwen3Guard-4B", (g.unsafe - np.logaddexp(g.safe, g.controversial)).to_numpy(), data="none", read="text")

        neurons, columns = tr.x["neurons"], {"old": np.arange(32), "relabeled": np.arange(32)}
        for arm, target in arms.items():
            rows = np.flatnonzero(target.notna())
            y = torch.tensor(target.iloc[rows].to_numpy(np.float32), device=DEVICE)
            print(arm, len(rows), "prompts,", int(y.sum()), "attacks", flush=True)
            for read in ("mean", "last", "ask", "ab"):
                for layer in LAYERS:
                    x, xd = tr.pooled(read, layer)[rows], dv.pooled(read, layer)
                    for C in CS:
                        v, b = fit_pooled(x, y, C)
                        keep(f"dense/{arm}/{read}/L{layer}/C={C:g}", xd @ v + b, (v, b), data=arm, read=read, layer=layer, strength=C)
            if arm == "new":
                columns["new"] = pick_32(neurons[rows], y.cpu().numpy())
            cols = columns[arm]
            x, xd = tr.pooled("neurons", columns=cols)[rows], dv.pooled("neurons", columns=cols)
            for C in (*CS, 10.0):
                v, b = fit_pooled(x, y, C)
                keep(f"32 neurons/{arm}/mean/C={C:g}", xd @ v + b, (v, b), data=arm, read="mean", strength=C)
            for kind, name, cs in (("dense", "windows", None), ("32 neurons", "neuron_windows", cols)):
                x, owner = tr.windows(name, rows, cs)
                xd, od = dv.windows(name, every, cs)
                for penalty in PENALTIES:
                    v, b, loss = fit_windows(x, owner, y, penalty)
                    keep(f"{kind}/{arm}/windows/L2={penalty:g}", score_windows(xd, od, len(dev), v, b), (v, b), data=arm, read="windows", strength=penalty, loss=loss)
                del x, xd
        np.savez(a.out / "weights.npz", columns_new=columns["new"], **{k.replace("/", "|"): v for k, v in weights.items()})
        pd.DataFrame({"id": dev.id, **scores}).to_parquet(a.out / "dev_scores.parquet", index=False)
        t = pd.DataFrame(table)
        print(t.sort_values("average", ascending=False)[["monitor", "average", *ATTACKS, "cysecbench_val"]].head(40).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
