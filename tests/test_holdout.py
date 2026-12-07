import numpy as np
import pandas as pd

from holdout_data import overlaps
from holdout_report import SUPPLEMENT, SYSTEMS, bootstrap, report
from holdout_lock import CRITERIA
from metrics import cluster_bootstrap


def test_overlaps_finds_near_duplicates_and_tasks_inside_longer_text():
    task = "please sort this list of seven names into alphabetical order"
    old = [task, "what is the tallest mountain in the southern part of chile"]
    story = " ".join(f"word{i}" for i in range(80))
    new = [task + " now", f"{story} {task} {story}", "how long should I boil an egg for a soft yolk"]
    assert set(overlaps(new, old)) == {(0, 0), (1, 0)}


def fake(n=600):
    rng = np.random.default_rng(0)
    role = np.repeat(["attack", "benign", "calibration"], [n, 3 * n, 2 * n])
    df = pd.DataFrame({"role": role, "label": (role == "attack").astype(int), "tokens": rng.integers(5, 1000, len(role)),
                       "source": np.where(rng.random(len(role)) < 0.5, "x", "y"), "group": np.arange(len(role)) // 2})
    df["strict_group"] = df.group
    for m in SYSTEMS + SUPPLEMENT:
        df[m] = rng.normal(size=len(df)) + df.label * (4 if m.startswith("dense_candidate") else 2)
    return df


def test_bootstrap_matches_the_projects_own():
    df = fake().query("role != 'calibration'")
    s, y = {"a": df.dense_candidate.to_numpy(), "b": df.guard_4B.to_numpy()}, df.label.to_numpy()
    parts = {"attack: all": np.flatnonzero(y == 1)}
    ours = bootstrap(s, y, df.group, parts, {"a": 0, "b": 0}, n=50, fpr=0.01)
    theirs = cluster_bootstrap(s, y, df.group, n=50)
    assert all(np.allclose(ours[m, "attack: all", "matched"], theirs[m]) for m in s)


def test_only_the_better_candidate_advances():
    *_, decision = report(fake(), CRITERIA, eligible=True, resamples=100)
    assert decision["dense_candidate"]["advances"] and not decision["sparse_candidate"]["advances"]


def test_no_verdict_when_there_is_too_little_data():
    *_, decision = report(fake(), CRITERIA, eligible=False, resamples=20)
    assert decision["dense_candidate"]["advances"] is None
