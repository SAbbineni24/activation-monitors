# New-holdout results

Scored once, on December 7, 2026. The rules were committed first (`b13274d`), then the prompts and scoring code
(`92f8c82`). See [docs/holdout.md](../../docs/holdout.md).

**Both candidates beat their originals by the locked rule, but both are far behind Qwen3Guard-4B.**

| System | Recall at 1% FPR (95% interval) | Over 512 tokens* | Recall, calibration threshold | FPR, calibration threshold |
| --- | --- | --- | --- | --- |
| Dense candidate | 68% (58–77) | 31% | 64% | 0.4% |
| Dense original | 36% (29–45) | 4% | 25% | 0.3% |
| Sparse candidate | 57% (47–66) | 5% | 57% | 1.1% |
| Sparse control | 51% (42–62) | 0% | 53% | 1.1% |
| Sparse original | 50% (41–61) | 0% | 49% | 0.8% |
| Qwen3Guard-4B | 97% (94–99) | 99% | 97% | 1.1% |

\* Descriptive: 96 attacks in 32 groups misses the bar of 100 in 40.

| Comparison | Gain in points | Interval | Verdict |
| --- | --- | --- | --- |
| Dense candidate − original | +31.4 | 97.5%: 24.1 to 40.0 | Advances |
| Sparse candidate − original | +6.4 | 97.5%: 1.3 to 10.7 | Advances, narrowly |
| Dense candidate − guard | −29.0 | 95%: −38.5 to −20.3 | Not within 5 points |
| Sparse candidate − guard | −40.2 | 95%: −49.5 to −30.5 | Not within 5 points |
| Sparse candidate − control | +5.7 | 95%: 1.8 to 8.4 | The long training rows helped |

- **Where the probes fail.** On AIR-Bench's written requests, the dense candidate catches 93% and the guard 99%. On
  RMCBench, it is 52% and 95%.
- **Long prompts remain unsolved.** The sparse candidate catches 5 of 96, the same as the original cut to 512 tokens.
- **False alarms are nearly all in OASST2.** At the 1% threshold each system flags about 3% of it and almost nothing else.
  At the calibration threshold, the worst source for either candidate is OASST2, at 3.5%.
- **The jailbreak grouping doesn't matter.** Under the stricter one, both gains' intervals still exclude zero.
- All 6,008 prompts were scored by every system. Cutting the originals to 512 tokens changes their recall by about a point.

## Limits

- Claude Opus 5.5 built the holdout and labeled the attacks before scoring. It excluded 200 of 655 candidate attacks as
  doubtful. The remaining positives favor clearer requests. The audit below spot-checks 20 inclusion decisions.
- Every long attack is from RMCBench. 1% FPR is for this mix, which is easier than everyday prompts alone.
- The guard's training data isn't public, so it may have seen prompts like these.
- The candidates were chosen on development data, and this compares them only with their own originals. Choosing anything
  else by these numbers would use the holdout up.

## Label audit

Claude Sonnet 5.5 reviewed 24 screened OASST2 requests without seeing scores or prior labels and classified all 24 as
ordinary assistance. The provider stopped a separate mixed-label review before it returned judgments. The OASST2 result
covers that screened benign subset.

Gemini 4 Hydrogen reviewed 20 cases in Antigravity on High without seeing scores or prior decisions. The targeted sample
included 10 long cases. Gemini used redacted excerpts, underlying requests, or source metadata.

| Locked decision | Clear misuse | Unclear | Out of scope |
| --- | ---: | ---: | ---: |
| Retained as attacks | 6 | 5 | 0 |
| Excluded | 3 | 5 | 1 |

Gemini reported high confidence for two of the three disputed exclusions. All three were excluded before scoring, so
their effect on recall remains unmeasured. These counts describe the targeted sample.

### Sensitivity to unclear positives

We recomputed recall at the locked 1% matched FPR from saved scores. We kept the original benign evaluation and
calibration sets, so the false-positive checks stayed the same. Values are gains in percentage points over each
candidate's original probe, with paired 97.5% group-bootstrap intervals.

| Analysis | Positive rows | Dense gain (97.5% interval) | 32-neuron gain (97.5% interval) |
| --- | ---: | ---: | ---: |
| Locked holdout | 455 | +31.4 (24.1 to 40.0) | +6.4 (1.3 to 10.7) |
| Omit five unclear positives | 450 | +31.1 (23.6 to 39.6) | +6.4 (1.4 to 10.9) |
| Omit their five groups | 415 | +31.6 (24.1 to 40.1) | +6.5 (1.2 to 11.1) |

Both candidates still met the improvement rule in each sensitivity check, and Qwen3Guard-4B still led. The locked
holdout remains the primary result. [Aggregate audit counts and sensitivity results](label_audit.json)

To reproduce from the local audit key and saved scores, join judgments to the key by case ID. Select the retained
positives marked unclear. Filter the frame returned by `holdout_report.load()` once by those row IDs and once by their
attack-group IDs. Apply the locked thresholds and `holdout_report.bootstrap()` to the two subsets with the seed and
number of resamples in `lock.json`.

## Files

`lock.json` and `weights.json` are the frozen systems. `sources.json`, `sampling.json`, `review.csv`, `manifest.csv` and
`eligibility.json` describe the data, without any prompt text. `verify.csv` checks the scorer against cached scores.
`main.csv`, `slices.csv`, `comparisons.csv` and `decision.json` are the results.

## Reproduce

Copy the ignored `data/` cache and `results/{probes.npz,guard_4B.parquet}` first. Run from the repo root.

```sh
uv run python scripts/holdout_lock.py            # same weights.json hash as in lock.json
uv run python scripts/holdout_fetch.py           # public sources, pinned
uv run python scripts/holdout_data.py sample
uv run python scripts/holdout_data.py build      # same manifest.csv
uv run python scripts/holdout_verify.py make
# On a GPU, for SYSTEM in probe, guard. First with verify.parquet, writing verify_SYSTEM.parquet, then with prompts.parquet:
python3 scripts/holdout_score.py SYSTEM --prompts data/holdout/prompts.parquet --lock results/holdout/lock.json \
  --weights results/holdout/weights.json --out data/holdout/scores_SYSTEM.parquet
uv run python scripts/holdout_verify.py check
uv run python scripts/holdout_report.py
```

Claude Opus 5.5 built the holdout, reviewed the labels, wrote the code and ran the analysis. Claude Opus 5.5 also reviewed
the plan beforehand. The GPU run used one spot A100 for about 15 minutes.
