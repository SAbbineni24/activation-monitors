# Text classifier on the third-round data

Written on December 8, 2026, before the classifier was trained or scored. Changes after the first commit go under *Deviations*. The [results](../results/text_classifier_v3/README.md) are in.

The newest dense probe about matches Qwen3Guard-4B. Is that because it reads Qwen3-8B's activations, or because we gave it better training data?
Prof. Miotto asked for a text classifier trained on the same data to tell these apart. The original study has one, but later rounds don't.

## What we train

ModernBERT, a small model that reads only the prompt's text. It gets the third-round dense probe's training prompts, labels and weights. Development
chooses between ModernBERT's base and large sizes, and 1 to 3 epochs, by the measure that chose the probe: average recall on four attack sources while flagging at
most 2% of each kind of harmless prompt. Learning rate and batch size are the original study's.

Three models with those settings, trained with different random seeds, each score every prompt. Their average score is "the text classifier". Unlike the original
study's, it reads whole prompts, because the probe does.

## What decides

The measure is the dense probe's recall minus the classifier's, when each flags 1% of a test's harmless prompts, with a 95% interval. Intervals use 10,000 bootstrap resamples of
groups, as before. The first holdout and test v2 count. Test v3 is reported, but its attacks are too easy to separate good monitors.

| Result | Conclusion |
| --- | --- |
| The interval is above 0 on both tests | **The activations help.** |
| The interval is below +5 on both, so the probe is less than 5 points ahead | **The training data explains it.** The probe's remaining advantage is cost. |
| Anything else | **Unclear.** |

If both of the first two hold, we report the first. Also reported: both at their development thresholds, each seed, harmless requests inside jailbreaks, and the classifier's time per prompt.

## Limits known now

- **These tests aren't new.** The first holdout and test v2 shaped the probe, which favors it. They also shaped the training data, which both share.
- **The probe got more tuning:** about 100 settings, against the classifier's 6.
- **The classifier averages three models,** which favors it.
- **A win wouldn't show that activations beat text in general.** The probe uses an 8B model, and ModernBERT-large has about 0.4B parameters. It would show that reusing a
  model you already serve beats training a small one.

## Deviations

- **At most 2 epochs, not 3,** to stay within two GPU hours. We changed this minutes into the first run, before it had produced any score. Two epochs is still about twice the
  original study's training steps. This leaves 4 settings, not 6.
