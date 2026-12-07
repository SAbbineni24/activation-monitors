import numpy as np

from metrics import cluster_bootstrap, holm, recall_at_fpr, threshold_at_fpr


def test_threshold_flags_at_most_the_target_rate():
    rng = np.random.default_rng(0)
    for n in (300, 750, 3000):
        b = rng.normal(size=n)
        flagged = (b > threshold_at_fpr(b)).mean()
        assert flagged <= 0.01 and flagged > 0.01 - 1.5 / n


def test_ties_never_exceed_the_target_rate():
    b = np.r_[np.zeros(900), np.ones(100)]  # 10% share the top score
    assert (b > threshold_at_fpr(b)).mean() <= 0.01


def test_recall_extremes():
    b = np.linspace(0, 1, 1000)
    assert recall_at_fpr(np.full(50, 2.0), b) == 1
    assert recall_at_fpr(np.full(50, -1.0), b) == 0


def test_bootstrap_centers_on_the_point_estimate_and_pairs_monitors():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(800), np.zeros(3000)].astype(int)
    s = rng.normal(size=3800) + 2.5 * y
    boot = cluster_bootstrap({"a": s, "same": s.copy()}, y, np.arange(3800), n=400)
    assert abs(boot["a"].mean() - recall_at_fpr(s[y == 1], s[y == 0])) < 0.02
    assert (boot["a"] == boot["same"]).all()


def test_bootstrap_is_wider_when_prompts_repeat():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(500), np.zeros(2000)].astype(int)
    base = rng.normal(size=250) + 2.5 * np.r_[np.ones(50), np.zeros(200)]
    s = np.repeat(base, 10)  # every prompt appears ten times; 10% FPR keeps the cutoff off a handful of prompts
    groups = np.repeat(np.arange(250), 10)
    wide = cluster_bootstrap({"m": s}, y, groups, n=300, fpr=0.1)["m"].std()
    narrow = cluster_bootstrap({"m": s}, y, np.arange(2500), n=300, fpr=0.1)["m"].std()
    assert wide > 1.5 * narrow


def test_holm_matches_a_worked_example():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert {k: round(v, 4) for k, v in out.items()} == {"a": 0.03, "c": 0.06, "b": 0.06}
