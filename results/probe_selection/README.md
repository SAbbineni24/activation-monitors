# Probe selection on development data

Run from the worktree root after copying or cloning the original `data/` cache.

```sh
uv run python scripts/probe_selection.py dense
uv run python scripts/probe_selection.py sparse-preview
# Run the extraction on a CUDA host with the train and validation prompts.
uv run python scripts/probe_fold_neurons.py --batch 20
uv run python scripts/probe_selection.py sparse
```

The four source holdouts come from `scripts/new_sources.py`. Each holds out 20%
of the training groups for threshold calibration and keeps those rows outside
the fit. The dense comparison crosses layer, pooling and regularization with
one fit per setting and fold. It also checks a fixed average of the two
regularized layer-20 scores after standardizing on fitting rows. The sparse
preview uses the original 4,096-neuron shortlist. The fold-local rerun computes
shortlist moments using each fold's fitting data. Both sparse runs repeat
32-neuron selection with five explicitly seeded fits so the order of fits
cannot affect comparisons. Every seed is scored separately.

`recall_at_1pct` recomputes the threshold on the evaluation negatives.
`fixed_recall` and `fixed_fpr` apply the separate calibration threshold.
`delta_low` and `delta_high` are paired 95% bootstrap intervals within each
fold and seed against the baseline for that experiment. The intervals resample
evaluation groups with fitted scores held fixed. Three checks share evaluation
rows, so their average is descriptive.

Codex wrote and ran these analyses on December 7, 2026.
