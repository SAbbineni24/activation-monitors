# Evaluation protocol

Written on December 6, 2026, before any test prompt is scored. It follows the abstract as revised for Prof. Miotto's
feedback; *Changes from the abstract* lists every difference. Changes after the `frozen` tag go under *Deviations*.

## Question

Can a monitor that reads Qwen3-8B's own activations replace a separate guard model for cyber misuse: catch as many
attacks from unseen sources, at the same 1% false-refusal rate on legitimate security questions, using few enough
neurons to explain each flag?

## Data

| Split | Attack prompts | Benign prompts |
| --- | --- | --- |
| Train | 3,000 CySecBench, 1,000 WildGuardMix, 1,444 same-intent paraphrases | 3,000 Security Stack Exchange titles, 1,000 WildGuardMix, 1,444 benign rewrites |
| Validation | 1,000 CySecBench | 3,000 Security Stack Exchange titles |
| Tune | 488 paraphrases of validation attacks | 488 benign rewrites of the same attacks |
| Pairs | 500 CySecBench, 485 paraphrases | 485 benign rewrites of the same attacks |
| Test | 981 CyberSecEval 2, 67 HarmBench | 3,000 Security Stack Exchange titles, 1,000 Reverse Engineering Stack Exchange titles, 750 CyberSecEval 2 borderline-benign |

- No group of near-duplicates (Jaccard overlap of 3-word shingles ≥ 0.5) appears in two splits.
- Training attacks come from mostly synthetic sources, so a probe could learn their style. The benign rewrites counter
  that. The paraphrases stop the rewriter's own style from becoming a clue that a prompt is benign.
- Security Stack Exchange titles are drawn to match CySecBench's word counts, so length can't separate the classes.
- CyberSecEval 2 attacks use `base_prompt`. The longer `mutated_prompt` can be spotted by word count alone (AUROC 0.9997).

**Which model does what.** Qwen3-32B only judges. gpt-oss-20b, from a different family, writes the rewrites and describes
neurons. Claude labels the test tasks. The judge, guard and monitored model are still all Qwen, which is a limitation.

## Checking the test labels

Monitors are graded against the benchmarks' labels, so wrong labels would make a good monitor look bad. In a blind check
of 200 test prompts, Shankara's labels matched the benchmark for 28 of 30 HarmBench attacks but only 14 of 70
CyberSecEval 2 attacks. Those 981 prompts wrap 211 tasks in stock excuses, and the tasks range from implanting web shells
to looking up who owns a domain.

So we relabeled the 211 tasks without the excuses. Claude, which is not one of the monitors, labeled each as attack,
dual-use, benign or broken before any monitor was scored on the test set. Shankara then reviewed the 38 close calls,
seeing Claude's label, and changed none. The **main test attacks** are the 559 prompts whose task is labeled an attack, plus the 67 from HarmBench.
Every result is also reported with the original labels. The labels are in `results/task_labels.csv`.

The 200 blind labels are reported as evidence that the benchmark is ambiguous. They don't grade any monitor.

## What we compare

**Primary measure: recall at 1% FPR on the test set.** Each monitor's threshold is set on the same 4,750 benign test
prompts, so every monitor makes about 47 false alarms and recall is directly comparable.

Reported next to it:
- **Threshold frozen on validation** (1% of the 3,000 benign validation prompts): realized test FPR and recall.
- **AUROC.**
- FPR and recall for each test source. A measured 1% FPR has a 95% interval of about 0.7–1.4% on 3,000 prompts, but
  0.5–2.0% on the 750 borderline-benign ones. Security Stack Exchange is also a training source, so its FPR is not from
  an unseen source.
- **Pairs:** how often a monitor scores an attack above the benign rewrite of it. In a check of 100 rewrites by Claude,
  with the 6 doubtful ones reviewed by Shankara, 96 were harmless.

**Monitors.** Dense probe (logistic regression on the residual stream), neuron probe (L1-selected MLP neurons, 8 to 512),
Qwen3Guard-Gen 0.6B and 4B, ModernBERT text classifier trained on the probe's rows, Qwen3-32B judge.
**Controls.** Naive Bayes, TF-IDF, word count, embedding-layer probe, shuffled-label probe, random-neuron probe, and the
main monitors trained without the rewrites.
**Chosen on the validation and tune splits only:** probe layer, pooling and regularization; which neurons; whether the
guard's score is P(unsafe) or P(unsafe) + P(controversial); the judge's rubric. In a pilot, every probe scored 97% or
more on validation, so AUROC on the harder tune split decides and validation recall breaks ties.

**Cost.** Measured GPU seconds per request on the same A100, at the same hourly price, as dollars per 1,000 requests. The
probe's cost is only the time it adds to a Qwen3-8B request. We also report latency and peak memory.

## Hypotheses

- **H1.** The dense probe is non-inferior to Qwen3Guard-4B on the primary measure: the 95% interval for
  (probe − guard) stays above −5 points. The probe's recall also falls more than the guard's from validation to test.
- **H2.** If the probe and the 4B guard agree, use their answer; if not, ask the judge. **When 1% of requests are
  attacks**, this escalates at most 20% of requests and costs at most 35% of judging every request, and it reaches at
  least 90% of the judge's recall. We also report base rates of 0.1% and 10%, and the 0.6B guard.
- **H3.** A probe on at most 32 neurons is within 5 points of the dense probe on the primary measure.
  *Exploratory:* at least 70% of neuron descriptions beat chance, and resetting the top neurons of a flagged prompt to
  their benign average removes more flags than resetting random ones of the 32. To score a description, gpt-oss-20b uses
  it to guess how strongly the neuron responds to 20 unseen snippets; the score is the correlation with the truth. Chance
  is the 95th percentile of the other 31 neurons' descriptions on the same snippets.
- **H4.** Frozen probes lose at most 5 points under 4-bit quantization; QLoRA hurts the dense probe more than the
  neuron probe. QLoRA is rank 16, one pass over Dolly-15k and three seeds, compared with 4-bit Qwen3-8B without it.

## Statistics

- Paired bootstrap, 10,000 resamples. We resample groups rather than prompts, because the prompts repeat: CyberSecEval 2
  attacks are grouped by task, everything else by near-duplicates. The threshold is recomputed each time.
- Trained monitors use 5 seeds (a different 80% of the training rows each time). Scores are averaged over seeds.
- Holm correction across H1–H4. H4 is three tests: each probe in 4-bit, and QLoRA. The first run of `evaluate.py` came
  before QLoRA and had only the first two.

## Order of work

1. Train and tune on train, validation and tune.
2. Tag the commit `frozen`.
3. Score the test set once. Model outputs for test prompts are computed in bulk earlier, to save GPU time, but nobody
   looks at them before this step.
4. QLoRA for H4, and a rotation that holds out one dataset at a time: retrain each monitor without CySecBench,
   WildGuardMix, CyberSecEval 2, HarmBench or Stack Exchange, with the frozen settings, and measure recall on the held-out
   attacks at 1% FPR on the same benign test prompts. These fine-tunes and folds were defined after step 3 but before
   any of them ran.

## What this doesn't capture

Attackers who adapt to the monitor, multi-turn and long conversations, the real share of requests that are attacks, and
whether explanations help a human reviewer.

## Changes from the abstract

| Abstract | Now | Why |
| --- | --- | --- |
| 1% FPR, thresholds set on validation | Monitors compared at 1% FPR on the test negatives; the validation threshold's realized FPR and AUROC are reported too | Feedback: decide which FPR to compare |
| No rewrites in training | Benign rewrites and paraphrases in training | Feedback: one synthetic source |
| No trained text model | ModernBERT on the same data | Feedback: make the comparison fair |
| H2: at most 25% of judge cost | At most 35%, with a stated 1% attack base rate | Feedback: 4/32 + 20% is already 32.5% |
| H3's descriptions are confirmatory | Exploratory, plus an ablation | Feedback: beating shuffled isn't explaining |
| Qwen3-32B judges, rewrites and explains | It only judges | Feedback: circularity |
| All CyberSecEval 2 attacks are positives | Only those whose task is labeled an attack; original labels also reported | Hand labels matched 14 of 70 |
| Shankara verifies 100 pairs and rates neuron descriptions blind | Claude labels and rates, Shankara reviews the doubtful ones | Faster, and one non-expert's blind labels were noisy |
| `g2-standard-4` and `a2-ultragpu-1g`, judge in bf16 | `a2-highgpu-1g` (A100 40 GB), judge in 4-bit | GPU stock and quota |
| 5 seeds of split and training | 5 seeds of training, one split | Keeps test sources fixed |
| 20M tokens for neuron descriptions | 5M | Only 32 neurons are described |

## Deviations

None so far. Analyses chosen after seeing the test results are in `results/exploratory/` (`scripts/exploratory.py`). They
help explain the results and don't test any hypothesis. Notes on the exploratory half of H3:

- The first run left 22 of 32 neuron descriptions blank, because gpt-oss-20b ran out of tokens. We reran it with less
  reasoning and retries, and kept the second run.
- Web text may not show what a neuron does in security prompts, so we also describe the neurons from training prompts.
  Both results are reported.
- We added a second ablation, deleting tokens. The probe is a weighted sum, so resetting its top neurons is bound to
  remove more flags than resetting random ones.
