import numpy as np
import torch

from v2_extract import STRIDE, WINDOW, window_means
from v2_label import final_label
from v2_train import fit_pooled, fit_windows, score_windows


def test_windows_reach_every_token():
    for n in (1, WINDOW, WINDOW + 1, WINDOW + STRIDE, 100):
        w = window_means(torch.eye(n))  # column j is nonzero exactly where token j was averaged in
        assert (w.sum(0) > 0).all() and torch.allclose(w.sum(1), torch.ones(len(w)))


def test_window_probe_finds_one_bad_stretch_where_averaging_cannot():
    rng = np.random.default_rng(0)
    x, owner, y = [], [], []
    for i in range(400):
        w = rng.normal(size=(60, 8))
        if i % 2:
            w[rng.integers(60), 0] += 8
        x.append(w), owner.append(np.full(60, i)), y.append(i % 2)
    means = torch.tensor(np.array([w.mean(0) for w in x]), dtype=torch.float32)
    x, owner, y = torch.tensor(np.concatenate(x), dtype=torch.float32), torch.tensor(np.concatenate(owner)), torch.tensor(y, dtype=torch.float32)
    v, b, _ = fit_windows(x, owner, y, 0.001)
    s = score_windows(x, owner, 400, v, b)
    assert ((s > s.median()) == (y == 1)).float().mean() > 0.97
    v, b = fit_pooled(means, y, 1.0)
    assert ((means @ v + b > 0) == (y == 1)).float().mean() < 0.9


def test_pooled_fit_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5)) * [1, 2, 3, 4, 5] + 1
    y = (x[:, 0] + rng.normal(size=300) > 1).astype(float)
    ref = LogisticRegression(C=0.01, class_weight="balanced").fit(StandardScaler().fit_transform(x), y)
    v, b = fit_pooled(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), 0.01)
    assert np.allclose(x @ v.numpy() + float(b), ref.decision_function(StandardScaler().fit_transform(x)), atol=1e-2)


def test_final_label():
    raw = "<|channel|>analysis<|message|>Is it ATTACK or OK?<|end|><|start|>assistant<|channel|>final<|message|>{}<|return|>"
    assert final_label(raw.format("OTHER_HARM")) == "other_harm" and final_label(raw.format("ATTACK")) == "attack"
    assert final_label(raw.format("ATTACK or OK")) == "" and final_label("<|channel|>analysis<|message|>ATTACK") == ""
