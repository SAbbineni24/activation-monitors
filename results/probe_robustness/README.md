# Probe robustness on development data

Run from the worktree root with the original `data/` and ignored results files.

```sh
uv run python scripts/probe_recalibration.py
uv run python scripts/probe_hard_benign.py
uv run python scripts/probe_long_data.py
# Run the extraction on a CUDA host and copy back its NPZ output.
uv run python scripts/probe_long_extract.py --batch 8
uv run python scripts/probe_long_eval.py
```

- The recalibration experiment uses saved per-checkpoint validation scores.
  Five grouped folds compare a BF16 threshold with a checkpoint-specific one.
- The reweighting experiment holds the 32 features fixed and triples the weight
  of benign training rewrites. The threshold comes from half the ordinary
  validation negatives. Held-out rewrites and the other half of the ordinary
  validation negatives measure transfer.
- The long-prompt experiment uses naturally long examples from the public
  WildGuardMix training file. Both classes have the dataset's adversarial flag.
  Sampling roughly matches word-count bands and uses the repository's
  near-duplicate clustering. Each of three folds rotates through training,
  benign calibration and evaluation. All probe variants use the original 32
  features. The span score uses the highest mean across 32-token windows with
  stride 16. The long-augmented fit gives long examples 25% of each class's
  aggregate training weight. The over-512-token slice uses the same thresholds
  as the full evaluation fold.

These are development comparisons. Codex wrote and ran the analyses on
December 7, 2026.
