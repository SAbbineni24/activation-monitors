# What the newest probe costs to run

Measured on December 8, 2026, on an A100 (40 GB) at bf16, with `scripts/v3_cost.py`. No test prompts were used.

**Next to a Qwen3-8B you already serve, the third-round dense probe adds almost no memory and is faster than Qwen3Guard-4B at every
length.** The guard needs at least 8.1 GB more.

| Prompt tokens | Probe, ms | 4B guard, ms | 0.6B guard, ms | Probe, peak GB | 4B guard, peak GB | 0.6B guard, peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 9.3 | 13.8 | 8.8 | 0.04 | 8.2 | 1.2 |
| 256 | 10.2 | 23.1 | 9.4 | 0.00 | 8.2 | 1.3 |
| 1,024 | 10.2 | 67.7 | 17.7 | 0.00 | 8.5 | 1.3 |
| 4,096 | 16.5 | 237.6 | 61.9 | 0.00 | 9.4 | 1.7 |
| 8,192 | 24.9 | 507.1 | 135.8 | 0.00 | 10.7 | 2.1 |

Added time per prompt and added memory, in batches of four. Batches of 1 and 16 are in `cost.jsonl`. The guards' times are the faster of reading
everything and caching their fixed instructions. The probe's peak is how much it raises Qwen3-8B's own peak, which it reaches while reading the prompt.

- **Both questions run in one pass that stops at layer 24.** Asked one at a time through all 36 layers, as in the experiments, they take 27.9 ms at
  1,024 tokens instead of 9.9.
- **The scores match.** On 600 development prompts, 4 decisions differ from the saved ones. Rerunning the experiments' own method changes 3, because
  scores shift slightly with how prompts are batched (`check.json`).
- **The cache is identical afterward** on all 600, so Qwen3-8B can go on to answer.

## Limits

- These are Hugging Face Transformers times. A production server like vLLM would be faster for both, and would need custom code for the probe.
- The probe only works if you serve the model yourself. Without Qwen3-8B already running, it would need all 16.4 GB.
- The guards could be shrunk to 4-bit, which would narrow the memory gap.
- We haven't run anything on a 24 GB GPU. Qwen3-8B and the 4B guard have 24.4 GB of weights between them, so they shouldn't fit.

## Reproduce

Needs the private development prompts in `gs://coms4995-fme-monitors-runs/`, plus this repo's `results/test_v3/lock.json` and `weights.json`.

```bash
python3 scripts/v3_cost.py BUCKET               # GPU, about 10 minutes
python3 scripts/v3_cost.py BUCKET --check-only  # only check.json
```
