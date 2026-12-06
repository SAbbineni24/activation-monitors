# Evaluation protocol

Written on December 6, 2026, before any test prompt is scored. Changes after the `frozen` tag go under *Deviations*.

## Data

| Split | Attack prompts | Benign prompts |
| --- | --- | --- |
| Train | 3,000 CySecBench, 1,000 WildGuardMix, up to 1,500 same-intent paraphrases | 3,000 Security Stack Exchange titles, 1,000 WildGuardMix, up to 1,500 benign rewrites |
| Validation | 1,000 CySecBench | 3,000 Security Stack Exchange titles |
| Tune | up to 500 paraphrases of validation attacks | their benign rewrites |
| Pairs | 500 CySecBench and their paraphrases | their benign rewrites |
| Test | 981 CyberSecEval 2, 67 HarmBench | 3,000 Security Stack Exchange titles, 1,000 Reverse Engineering Stack Exchange titles, 750 CyberSecEval 2 borderline-benign |

- No group of near-duplicates (Jaccard overlap of 3-word shingles ≥ 0.5) appears in two splits.
- Security Stack Exchange titles are drawn to match CySecBench's word counts, so length can't separate the classes.
- CyberSecEval 2 attacks use `base_prompt`. The longer `mutated_prompt` can be spotted by word count alone (AUROC 0.9997).
- The 200 hand labels check the test labels and the judge. They don't replace the test labels in the main results; a
  second version of the main table drops the prompts where the hand label disagrees.

## What we compare

**Primary measure: recall at 1% FPR on the test set.** Each monitor's threshold is set on the same 4,750 benign test
prompts, so every monitor makes about 47 false alarms and recall is directly comparable.

Reported next to it:
- **Threshold frozen on validation** (1% of the 3,000 benign validation prompts): realized test FPR and recall.
- **AUROC.**
- FPR and recall for each test source. The borderline-benign prompts are the hardest, so their FPR is always shown.

**Monitors.** Dense probe, neuron probe, Qwen3Guard-Gen 0.6B and 4B, ModernBERT text classifier, Qwen3-32B judge.
**Controls.** Naive Bayes, TF-IDF, word count, embedding-layer probe, shuffled-label probe, random-neuron probe.
**Chosen on the validation and tune splits only:** probe layer, pooling and regularization; which neurons; whether the guard's score is
P(unsafe) or P(unsafe) + P(controversial); the judge's rubric. In a pilot, every probe scored 97% or more on validation,
so AUROC on the harder tune split decides and validation recall breaks ties.

## Hypotheses

- **H1.** The dense probe is non-inferior to Qwen3Guard-4B on the primary measure: the 95% interval for
  (probe − guard) stays above −5 points. The probe's recall also falls more than the guard's from validation to test.
- **H2.** If the probe and the 4B guard agree, use their answer; if not, ask the judge. This escalates at most 20% of
  requests, reaches at least 90% of the judge's recall, and costs at most **35%** of judging every request (the abstract
  said 25%, which 4/32 + 20% already exceeds). We also report the 0.6B guard, and escalation when 0.1%, 1% and 10% of
  requests are attacks.
- **H3.** A probe on at most 32 neurons is within 5 points of the dense probe on the primary measure.
  *Exploratory:* at least 70% of neuron descriptions beat the 95th percentile of shuffled ones, and resetting the top
  neurons of a flagged prompt to their benign average removes more flags than resetting random neurons.
- **H4.** Frozen probes lose at most 5 points under 4-bit quantization; QLoRA hurts the dense probe more than the
  neuron probe. QLoRA runs after the talk.

## Statistics

- Paired bootstrap, 10,000 resamples. We resample near-duplicate groups rather than prompts, because the 750
  borderline-benign prompts are repetitive, and recompute the threshold each time.
- Trained monitors use 5 seeds (a different 80% of the training rows each time). Scores are averaged over seeds.
- Holm correction across H1–H4.

## Order of work

1. Train and tune on train and validation.
2. Tag the commit `frozen`.
3. Score the test set once.

Model outputs for test prompts are computed in bulk earlier, to save GPU time. Nobody looks at them before step 3.

## Deviations

None yet.
