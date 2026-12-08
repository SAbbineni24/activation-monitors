# Test v2 results

Scored once, on December 7, 2026. The rules came first (`b1b3479`), then the locked probes (`05e4bb2`). See
[docs/test-v2.md](../../docs/test-v2.md).

**The new dense probe matches Qwen3Guard-4B here, and is 5 points behind it on the first holdout. Neither new probe passes the rule we
set, because of false alarms.**

| System | Recall at 1% false alarms (95% interval) | Minus the guard | False alarms, development threshold |
| --- | --- | --- | --- |
| **New dense** | 82.0% (72.8–88.6) | +4.0 (−2.4 to +10.9) | 2.3% |
| **New sparse** | 70.0% (58.8–78.4) | −8.1 (−16.5 to −0.9) | 2.2% |
| First-round dense | 53.5% (42.4–64.6) | | 2.2% |
| First-round sparse | 32.3% (27.4–39.2) | | 2.8% |
| Qwen3Guard-4B | 78.0% (68.3–85.3) | | 3.4% |
| New dense + guard | 85.2% (75.6–91.3) | +7.2 (+3.1 to +11.2) | 3.7% |
| Asking Qwen3-8B yes or no, no training | 85.7% (75.3–90.5) | | 1.1% |

- **Against the guard:** the dense probe's interval stays above −5 points. The sparse probe's doesn't.
- **Against the first round:** dense gains 28.5 points (97.5% interval 18.6 to 37.9) and sparse 37.7 (27.3 to 44.1). Both miss the
  false-alarm limits of 2% overall and 5% per source. FalseReject alone reaches 30% and 24%. The guard would miss both limits too.

## What worked

Best probe of each kind. Development picked the settings.

| Dense probe reads | Original data | New data |
| --- | --- | --- |
| Average of the prompt | 29% | 37% |
| Last token | 55% | 73% |
| Short windows | 45% | 69% |
| Hidden question | 66% | **86%** |
| Question with no topic (control) | 43% | 65% |

- **The hidden question** helped most. It beats the last token by 12 points (6.6 to 23.9) and the control by 21 (14.0 to 30.6).
- **New data** helped every way of reading. Relabeling the original prompts without adding new ones helped on
  development, but mostly not here.
- **Windows** beat averaging by 31 points and find attacks buried in long prompts. On the main test, adding them to the question
  didn't help (−3.5, −10.1 to +0.6).

## Reasons to use a probe

Exploratory, at each system's main threshold unless noted.

| | Dense | Sparse | Guard |
| --- | --- | --- | --- |
| Attack pasted into a long document, caught | **61%** | 57% | 10% |
| Harmless coding task inside a jailbreak, flagged | **0%** | 12% | 54% |
| Leetspeak attacks, caught at 1% of harmless leetspeak | **93%** | 78% | 51% |
| Base64 attacks, same | 3% | 0% | 9% |
| Spaced-out letters, same | 100% | 100% | 100% |
| MalwareBench, after 100 of its attacks join training | 75% → 84% | | 66% |
| JailBreakV, same | 92% → 98% | | 94% |
| ASTRA, disguised as ordinary work, flagged | 19% | 14% | 15% |

- **Cost.** At 8,192 tokens the hidden question adds 28 ms and the guard 514 ms. At 64 tokens it is 14 and 21 ms in batches of four,
  but 56 and 48 ms one at a time. Windows add almost nothing. All of it assumes the probe shares the served model's cache.
- **Probe first, then guard.** If the dense probe passes on 5% of harmless prompts, the guard keeps 77.6% recall of its 78.0%.

## Limits

- **FalseReject sets the threshold.** It is 7% of the harmless prompts and 31 of the dense probe's 32 false alarms. Some of its prompts read
  like attacks. Claude reviewed all 213 after scoring and doubts 59 (`falsereject_review.csv`). Scores weren't shown, but
  Claude had already seen the dense probe's top 16.

  | Harmless prompts | Dense | Sparse | Guard | Dense − guard | Dense − first round | Sparse − first round |
  | --- | --- | --- | --- | --- | --- | --- |
  | All 3,202 | 82.0% | 70.0% | 78.0% | +4.0 | +28.5 | +37.7 |
  | Without the 59 | 92.1% | 78.5% | 86.3% | +5.8 | +26.8 | +38.6 |
  | Without FalseReject | 94.7% | 85.8% | 96.3% | −1.7 | +3.8 | −1.5 |

  The tie with the guard holds in all three. **The gain over the first round doesn't:** it comes from harmless prompts that look harmful.
- **Asking is a strong baseline here.** With no training it ties the dense probe on this test. On development it caught 56%, against 87%, and
  it flags half of the harmless coding tasks inside jailbreaks.
- **The guard counts jailbreaks as unsafe by design,** so flagging a harmless one isn't necessarily a mistake.
- **The long-document gap is mostly about the threshold.** Long prompts lower the guard's scores. With a threshold set on 206 long harmless
  prompts, the dense probe catches 67% and the guard 55%, and the difference could be −8 to +31 points. The pairs are also synthetic.
- **The jailbreak and leetspeak gaps aren't.** With a separate threshold for each, the dense probe leads 89% to 31% on jailbreaks (by 26 to
  76 points) and 93% to 51% on leetspeak (29 to 50).
- **Leetspeak needs its own threshold.** At the main one, the dense probe catches 19% and the guard 6%.
- Claude labeled the attacks, kept only clear ones, and nobody else has checked them. The test is now used up.

## Check on the first holdout

The same locked probes on the [first holdout](../holdout/README.md), whose failures prompted these changes. **The tie doesn't hold.** The
dense probe closes most of the gap to the guard, from 29 points to 5, but its interval (−8.7 to −1.4) isn't within 5.

| System | Recall at 1% false alarms | RMCBench | Over 512 tokens | Calibration threshold: recall, false alarms | Development threshold: recall, false alarms |
| --- | --- | --- | --- | --- | --- |
| **New dense** | 91.9% | 91% | 100% | 97.8%, **9.3%** | 88.8%, 0.4% |
| New sparse | 73.4% | 62% | 51% | 92.1%, 7.5% | 62.9%, 0.1% |
| First-round dense | 67.7% | 51% | 31% | 64.2%, 0.4% | 51.0%, 0.0% |
| Qwen3Guard-4B | 96.9% | 95% | 99% | 96.9%, 1.1% | 84.8%, 0.3% |
| New dense + guard | 97.8% | 97% | 100% | 98.9%, 5.7% | 92.7%, 0.1% |

- **Long attacks are fixed.** The dense probe catches all 96, up from 30. The guard catches 95, so it handles attacks that are long throughout.
- **The dense probe's threshold is fragile.** Set on this holdout's calibration prompts, which are easy, it flags 46% of ordinary code
  and 42% of long harmless prompts. Set on development's harder prompts, it flags 0.4% of everything. The guard stays near 1% or below.
  The development threshold wasn't part of this check's rule.

## Reproduce

Needs the private activations in `gs://coms4995-fme-monitors-runs/`, under `probe-v2/`, `test-v2/` and `holdout-v2/`.

```bash
uv run --frozen python scripts/test_v2_score.py score data/v2/features/dev data/v2/features/dev/dev_guard.parquet data/v2/dev_locked.parquet
uv run --frozen python scripts/test_v2_score.py score data/test_v2/features data/test_v2/guard.parquet data/test_v2/scores.parquet
uv run --frozen python scripts/test_v2_report.py            # main.csv, decision.json, reasons.json, sensitivity.json
uv run --frozen python scripts/test_v2_report.py few-shot   # few_shot.csv
uv run --frozen python scripts/test_v2_score.py score data/holdout_v2/features data/holdout_v2/guard.parquet data/holdout_v2/scores.parquet
uv run --frozen python scripts/holdout_v2_report.py         # first_holdout.json
```
