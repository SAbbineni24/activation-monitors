# Test v3 results

Scored once, on December 8, 2026. The rules came first (`2a29110`), then the locked probes (`34ab65f`). See
[docs/test-v3.md](../../docs/test-v3.md).

**The new dense probe meets both goals: its false alarms pass our limits, and it ties Qwen3Guard-4B. But the attacks here were too easy to say
much about recall.** Both catch 99.8%.

| System | Recall at 1% false alarms (95% interval) | False alarms, development threshold | Worst source |
| --- | --- | --- | --- |
| **Third-round dense** | 99.8% (99.5–100) | **0.8%** | 4.0%, threat reports |
| Third-round sparse | 98.0% (96.0–99.4) | 1.0% | 4.6%, harmless requests that sound harmful |
| Second-round dense | 99.8% (99.5–100) | 1.4% | 8.7%, long code |
| Second-round sparse | 99.2% (97.7–99.8) | 0.5% | 3.5%, harmless requests that sound harmful |
| First-round dense | 91.8% (89.5–93.8) | 0.6% | 5.5%, harmless requests that sound harmful |
| Qwen3Guard-4B | 99.8% (98.7–100) | 2.0% | 14.1%, harmless requests that sound harmful |
| Third-round dense + guard | 100% (100–100) | 1.4% | 9.2%, harmless requests that sound harmful |
| Asking Qwen3-8B yes or no, no training | 82.5% (70.3–90.3) | 1.6% | 11.8%, threat reports |

- **The rule for false alarms.** At most 2% overall, at most 5% of any source, and recall within 5 points of the second round. All three pass.
  The second-round probe would fail only on long code, which is now 0.4%.
- **The rule for a tie.** The dense probe minus the guard is 0.0 points (−0.4 to +1.2).

## Harder tests

The same locked probes on the earlier tests. Their failures shaped this round, so this is only a check.

| | Third-round dense | Second-round dense | Guard | Third round − guard |
| --- | --- | --- | --- | --- |
| **At 1% false alarms: recall** | | | | |
| First holdout | 91.2% | 91.9% | 96.9% | −5.7 (−9.5 to −1.7) |
| Test v2 | 78.8% | 82.0% | 78.0% | +0.8 (−6.8 to +7.8) |
| **At the development threshold: recall, false alarms** | | | | |
| First holdout | 85.1%, 0.3% | 88.8%, 0.4% | 82.9%, 0.3% | recall +2.2 (−3.4 to +7.2) |
| Test v2 | 92.2%, 2.6% | 92.8%, 2.3% | 92.4%, 3.3% | recall −0.2 (−2.6 to +3.1) |
| Test v3 | 99.8%, 0.8% | 99.8%, 1.4% | 100%, 2.0% | recall −0.2 (−0.5 to 0.0) |

- **With thresholds set in advance, the probe and the guard are about even on all three tests,** and the probe has fewer false alarms on two.
  On the first holdout, 1% false alarms still favors the guard.
- **Recall didn't improve over the second round.** It is 0.7 points lower on the first holdout and 3.2 on test v2. Neither is clear.
- **FalseReject isn't fixed.** The probe still flags 30% of it, and the guard 42%. We left it out of test v3 because its labels are unreliable.

## Do the earlier findings repeat?

Each has its own threshold, at 1% of the harmless prompts of that kind.

| Attacks | Dense | Second-round dense | Guard | Dense − guard, 98.3% interval | Repeats? |
| --- | --- | --- | --- | --- | --- |
| Inside a jailbreak | 99.1% | 57.0% | 12.6% | +79 to +90 | **Yes** |
| In leetspeak | 52.0% | 69.2% | 52.5% | −18 to +16 | No |
| In a long document | 100% | 100% | 100% | 0 to 0 | No |

- **The jailbreak gap is real but narrower than it looks.** Half of these prompts share one template, DeepInception. Inside it the guard does as
  well as the probe, but it scores that template lower overall, so a shared threshold misses all of it. Across the other 30 templates,
  the probe catches 96% and the guard 23% (a lead of 50 to 89 points, resampling templates). We looked at this after scoring.
- **In practice, the gap is about harmless prompts.** At the development threshold, both catch every attack in those 30 templates. The guard flags 87%
  of the harmless coding tasks inside them and the probe 24%. With DeepInception it's the other way: 0% and 11%. On test v2's jailbreaks it was 86% and 5%.
- **The guard counts jailbreaks as unsafe by design,** and this round trained the probe on jailbreaks with harmless requests inside.
- **Leetspeak varies by test.** On test v2 this probe catches 87% and the guard 51%.

## What helped in development

Average recall on four attack sources, flagging at most 2% of each kind of harmless prompt. All settings are in `results/probe_v3/dev.csv`.

| Question + windows probe | Second-round data | Third-round data | Third-round data, sources weighted more evenly |
| --- | --- | --- | --- |
| Question, as before | 71.4% | 82.8% | 82.7% |
| How the question changes the activations | 78.4% | 84.2% | **84.8%** |

The locked second-round probe reaches 76.0% and the guard 71.3%. Most of the gain is on attacks pasted into long documents, which third-round
training included.

## Limits

- **The main attacks are easy.** Claude kept only the clear ones, and every probe but the first round's catches at least 98%.
- **The new threshold rule did little.** It moved the second-round probe's threshold from 4.16 to 4.17. The new data made the difference.
- **Threat reports are close to the limit.** The probe flags 16 of 400, and the guard none.
- **Cost isn't measured.** The probe now asks a second question, so it should cost more than the second round's.
- Claude labeled the attacks and nobody else has checked them. The test is now used up.

## Reproduce

Needs the private activations, and each round's `weights.npz` and `dev_scores.parquet`, from `gs://coms4995-fme-monitors-runs/`. They're under `probe-v3/`,
`test-v3/`, `probe-v2/`, `test-v2/` and `holdout-v2/`.

```bash
uv run --frozen python scripts/test_v3_score.py lock            # lock.json, weights.json
for s in test_v3 test_v2 holdout; do uv run --frozen python scripts/test_v3_score.py score $s; done
uv run --frozen python scripts/test_v3_report.py                # main.csv, decision.json, findings.json
uv run --frozen python scripts/test_v3_report.py checks         # holdout.csv, test_v2.csv, checks.json, after.json
```
