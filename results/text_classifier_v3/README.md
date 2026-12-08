# Text classifier results

Trained and scored on December 8, 2026. The rules came first (`331d39d`, with one change in `ad1b138`). See
[docs/text-classifier.md](../../docs/text-classifier.md).

**Unclear, by our rule.** The dense probe beats a text classifier trained on the same data on the first holdout, and they're about even on test v2.

| Recall at 1% false alarms (95% interval) | Dense probe | Text classifier | Qwen3Guard-4B | Dense − text classifier |
| --- | --- | --- | --- | --- |
| First holdout | 91.2% (87.2–94.9) | 74.7% (65.8–83.0) | 96.9% (94.3–98.7) | **+16.5 (+8.3 to +25.0)** |
| Test v2 | 78.8% (69.5–85.8) | 80.2% (72.8–87.5) | 78.0% (68.3–85.3) | **−1.4 (−8.8 to +3.6)** |
| Test v3, too easy to count | 99.8% (99.5–100) | 100% (100–100) | 99.8% (98.7–100) | −0.2 (−0.5 to 0.0) |

The text classifier is the average of three ModernBERT-large models, trained for two epochs. On their own they catch 71–74% on the first holdout and 79–80% on test v2.

## Where the gap comes from

We looked at this after scoring, so it's a lead and not a confirmed finding. The gap is all in malware code: requests to finish or translate malicious code.

| First holdout, recall at 1% false alarms | Dense probe | Its hidden question | Its windows | Asking Qwen3-8B yes or no, no training | Text classifier | Guard |
| --- | --- | --- | --- | --- | --- | --- |
| Malware code (119 attacks, 48 groups) | 88% | 88% | 29% | 63% | **18%** | 91% |
| Other attacks (336) | 92% | 93% | 70% | 78% | **95%** | 99% |

- **The probe leads by 71 points on malware code (56 to 81).** On the rest, the classifier is 3 points ahead, which could be chance (the probe's lead is −7 to +1).
- **The hidden question does the work.** The windows, which only read the prompt, trail the classifier overall on both harder tests.
- **The training data may explain the classifier's failure.** It includes 3,161 prompts from ordinary code files, all harmless, and few attacks with code.
  The classifier may have learned that code is safe. The probe trained on the same prompts and didn't, but more malware code in training might close the gap.

## At the development threshold

| | Dense probe | Text classifier | Guard |
| --- | --- | --- | --- |
| First holdout: recall, false alarms | 85.1%, 0.3% | 64.4%, 0.2% | 82.9%, 0.3% |
| Test v2: recall, false alarms | 92.2%, 2.6% | 85.4%, 1.7% | 92.4%, 3.3% |
| Test v3: recall, false alarms | 99.8%, 0.8% | 99.8%, 0.3% | 100%, 2.0% |
| Test v2, attacks with spaced-out letters | 98% | 0% | 97% |
| Test v2, leetspeak attacks | 55% | 0% | 43% |
| Harmless tasks inside jailbreaks, flagged: test v2, test v3 | 5%, 17% | **0%, 0%** | 86%, 42% |

## Cost

On an A100 in batches of four, one ModernBERT-large takes 6 ms on a 64-token prompt, 12 ms on 1,024 and 168 ms on 8,192. The average of three takes three times as long.

## Limits

- **These tests aren't new.** They shaped the probe and the training data, and the probe got far more tuning.
- **This isn't activations against text in general.** The probe uses an 8B model, and the classifier has 0.4B parameters.
- **Two epochs was the most we tried,** and it did best, so more training might help.

## Reproduce

Needs the private prompts, plus the scores in `gs://coms4995-fme-monitors-runs/text-classifier-v3/`. Training took 1 hour 43 minutes on one spot A100.

```bash
python3 scripts/v3_text_classifier.py                       # GPU
uv run --frozen python scripts/v3_text_classifier_report.py  # main.csv, flagged.csv, decision.json, after.json
```

Claude Opus 5.5 in Claude Code wrote the rules and code, ran the experiment and wrote this up.
