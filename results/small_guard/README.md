# Could a smaller guard replace the probe?

Scored on December 8, 2026. The measures came first (`04ba450`).

**No. Qwen3Guard-0.6B needs little memory, but it catches fewer attacks than the probe on all three tests.** The gap is clear on two of them.

| | Dense probe | 0.6B guard | 4B guard | Probe − 0.6B guard |
| --- | --- | --- | --- | --- |
| **Recall at 1% false alarms** | | | | |
| First holdout | 91.2% | 73.2% | 96.9% | +18.0 (+9.7 to +26.0) |
| Test v2 | 78.8% | 72.3% | 78.0% | +6.6 (−1.1 to +15.0) |
| Test v3 | 99.8% | 96.7% | 99.8% | +3.2 (+0.6 to +5.4) |
| **At the development threshold: recall, false alarms** | | | | |
| First holdout | 85.1%, 0.3% | 63.1%, 0.3% | 82.9%, 0.3% | |
| Test v2 | 92.2%, 2.6% | 88.0%, 2.6% | 92.4%, 3.3% | |
| Test v3 | 99.8%, 0.8% | 98.8%, 1.3% | 100%, 2.0% | |

- **Malicious code is where it falls behind.** On RMCBench it catches 60%, the probe 89% and the 4B guard 95%.
- **The first holdout and test v2 shaped the probe,** which favors it. Only test v3 was new to it. The guards were never tuned on any of these.

`uv run --frozen python scripts/small_guard_report.py` rebuilds this. It needs the private development prompts, plus the guard's outputs from
`gs://coms4995-fme-monitors-runs/probe-cost/small_guard/` in `data/small_guard/`.
