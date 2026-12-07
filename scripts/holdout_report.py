"""Compare the locked systems on the new holdout (CPU). Every rule is in docs/holdout.md and lock.json.

Reads results/holdout/manifest.csv and data/holdout/scores_{probe,guard}.parquet. Writes to results/holdout/:
  main.csv         each system: recall at 1% FPR on all holdout benign prompts, and results at its calibration threshold
  slices.csv       recall by attack source and length, FPR by benign source and length, at both thresholds
  comparisons.csv  paired differences in recall, also with the stricter jailbreak grouping
  decision.json    whether each candidate advances
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DATA, RESULTS
from metrics import interval, resample_weights, threshold_at_fpr

OUT = RESULTS / "holdout"
SYSTEMS = ["dense_candidate", "dense_original", "sparse_candidate", "sparse_control", "sparse_original", "guard_4B"]
SUPPLEMENT = ["dense_original_512", "sparse_original_512"]
COMPARE = [("dense_candidate", "dense_original"), ("sparse_candidate", "sparse_original"), ("dense_candidate", "guard_4B"),
           ("sparse_candidate", "guard_4B"), ("sparse_candidate", "sparse_control"), ("dense_candidate", "dense_original_512"),
           ("sparse_candidate", "sparse_original_512")]


def slices(df) -> dict[str, np.ndarray]:
    """Named subsets of holdout rows, each of one class."""
    long, out = (df.tokens > 512).to_numpy(), {}
    for role in ("attack", "benign"):
        r = (df.role == role).to_numpy()
        out |= {f"{role}: all": r, f"{role}: over 512 tokens": r & long, f"{role}: up to 512 tokens": r & ~long}
        out |= {f"{role}: {s}": r & (df.source == s).to_numpy() for s in sorted(df.source[r].unique())}
    return {k: np.flatnonzero(v) for k, v in out.items() if v.any()}


def bootstrap(scores, labels, groups, parts, fixed, n, fpr, seed=0):
    """Share of each slice flagged, on n paired resamples of groups.

    Returns {(system, slice, "matched" or "calibration"): n values}. "matched" recomputes the threshold on each resample's
    benign rows; "calibration" uses the fixed one.
    """
    benign = np.flatnonzero(labels == 0)
    order = {m: benign[np.argsort(-s[benign], kind="stable")] for m, s in scores.items()}
    out = {(m, p, k): np.full(n, np.nan) for m in scores for p in parts for k in ("matched", "calibration")}
    for t, w in enumerate(resample_weights(labels, groups, n, seed)):
        for m, s in scores.items():
            cum = np.cumsum(w[order[m]])
            cut = s[order[m][min(np.searchsorted(cum, np.floor(fpr * cum[-1]), side="right"), len(cum) - 1)]]
            for p, rows in parts.items():
                weight = w[rows]
                if weight.any():
                    for k, c in (("matched", cut), ("calibration", fixed[m])):
                        out[m, p, k][t] = np.average(s[rows] > c, weights=weight)
    return out


def load():
    df = pd.read_csv(OUT / "manifest.csv")
    for name in ("probe", "guard"):
        s = pd.read_parquet(DATA / f"holdout/scores_{name}.parquet")
        assert set(s.id) == set(df.id)
        s = s.set_index("id").loc[df.id].reset_index()
        assert (s.sha256 == df.sha256).all(), "scored text differs from the manifest"
        if name == "probe":
            assert (s.tokens == df.tokens).all()
            df = df.join(s[[c for c in SYSTEMS + SUPPLEMENT if c in s]])
        else:
            df["guard_4B"] = s.unsafe - np.logaddexp(s.safe, s.controversial)
    missing = df[SYSTEMS + SUPPLEMENT].isna().any(axis=1)
    return df[~missing].reset_index(drop=True), df[missing].groupby(["role", "source"]).size()


def decide(main, table, comparisons, criteria, eligible) -> dict:
    """The advancement rule. `table` is slices.csv's rows."""
    rule, out = criteria["advance"], {}
    for new, old in rule["pairs"].items():
        c = comparisons[(comparisons.system == new) & (comparisons.against == old) & (comparisons.slice == "attack: all")
                        & (comparisons.grouping == "main") & (comparisons.level == rule["interval"])].iloc[0]
        fpr = table[(table.system == new) & table.slice.str.startswith("benign: ") & (table.threshold == "calibration")].set_index("slice")
        source = fpr[~fpr.index.str.contains("all|tokens") & (fpr.rows >= rule["source_min_rows"])].flagged
        checks = {"gain": bool(c.difference >= rule["min_gain"]), "interval_excludes_zero": bool(c.low > 0),
                  "fpr_overall": bool(fpr.flagged["benign: all"] <= rule["max_operational_fpr"]),
                  "fpr_by_source": bool((source <= rule["max_source_fpr"]).all())}
        out[new] = {"against": old, "gain": c.difference, "low": c.low, "high": c.high, "operational_fpr": fpr.flagged["benign: all"],
                    "worst_source": source.idxmax(), "worst_source_fpr": source.max(), "checks": checks,
                    "advances": all(checks.values()) if eligible else None}
        g = comparisons[(comparisons.system == new) & (comparisons.against == "guard_4B") & (comparisons.slice == "attack: all")
                        & (comparisons.grouping == "main")].iloc[0]
        out[new]["within_5_of_guard"] = bool(g.low > -criteria["secondary"]["guard_margin"]) if eligible else None
    return out


def report(df, criteria, eligible, resamples):
    test, cal = df[df.role != "calibration"].reset_index(drop=True), df[df.role == "calibration"]
    names, y, fpr = SYSTEMS + SUPPLEMENT, test.label.to_numpy(), criteria["matched_fpr"]
    scores, parts = {m: test[m].to_numpy() for m in names}, slices(test)
    matched = {m: threshold_at_fpr(s[y == 0], fpr) for m, s in scores.items()}
    fixed = {m: threshold_at_fpr(cal[m], fpr) for m in names}
    cuts = {"matched": matched, "calibration": fixed}
    point = {(m, p, k): float((scores[m][r] > cuts[k][m]).mean()) for m in names for p, r in parts.items() for k in cuts}
    boots = {g: bootstrap(scores, y, test[c], parts, fixed, resamples, fpr, criteria["bootstrap"]["seed"])
             for g, c in (("main", "group"), ("strict", "strict_group"))}

    table = []
    for (m, p, k), v in point.items():
        low, high = interval(boots["main"][m, p, k][~np.isnan(boots["main"][m, p, k])])
        table.append({"system": m, "slice": p, "rows": len(parts[p]), "groups": test.group.iloc[parts[p]].nunique(), "threshold": k,
                      "flagged": v, "low": low, "high": high})
    table = pd.DataFrame(table)
    get = table.set_index(["system", "slice", "threshold"])
    main = pd.DataFrame([{"system": m, **{f"{n}{x}": get.loc[(m, f"{s}: all", k), c] for n, s, k in
                                          (("recall_at_1pct", "attack", "matched"), ("calibration_recall", "attack", "calibration"),
                                           ("calibration_fpr", "benign", "calibration"))
                                          for x, c in (("", "flagged"), ("_low", "low"), ("_high", "high"))},
                          "auroc": roc_auc_score(y, scores[m])} for m in names])
    comparisons = []
    for g, boot in boots.items():
        for a, b in COMPARE:
            for p in [p for p in parts if p.startswith("attack")]:
                delta = boot[a, p, "matched"] - boot[b, p, "matched"]
                for level in (0.95, 0.975):
                    low, high = interval(delta[~np.isnan(delta)], level)
                    comparisons.append({"grouping": g, "system": a, "against": b, "slice": p, "rows": len(parts[p]), "level": level,
                                        "difference": point[a, p, "matched"] - point[b, p, "matched"], "low": low, "high": high})
    comparisons = pd.DataFrame(comparisons)
    return main, table, comparisons, decide(main, table, comparisons, criteria, eligible)


def main():
    criteria = json.loads((OUT / "lock.json").read_text())["criteria"]
    eligible = json.loads((OUT / "eligibility.json").read_text())
    df, missing = load()
    summary, table, comparisons, decision = report(df, criteria, eligible["primary_met"], criteria["bootstrap"]["resamples"])
    for name, t in (("main", summary), ("slices", table), ("comparisons", comparisons)):
        t.round(5).to_csv(OUT / f"{name}.csv", index=False)
    decision = {"primary_eligible": eligible["primary_met"], "long_eligible": eligible["long_met"],
                "unscorable": {" ".join(k): int(v) for k, v in missing.items()}, "candidates": decision}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=1, default=float) + "\n")
    print(summary.round(3).to_string(), json.dumps(decision, indent=1, default=float), sep="\n")


if __name__ == "__main__":
    main()
