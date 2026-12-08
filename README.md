# Activation monitors

Can a probe on Qwen3-8B's own activations replace a separate guard model for cyber misuse? COMS 4995 course project.
The original study follows [docs/protocol.md](docs/protocol.md).

## Current probes

| Probe | What it reads | Weights |
| --- | --- | --- |
| **Dense**, from the third round | The most suspicious 16 tokens at layer 20, plus how a hidden question changes layer 24 | [weights.json](results/test_v3/weights.json) |
| **32 neurons**, from the second round | The most suspicious 16 tokens, in 32 neurons. The third round didn't improve it. | [weights.json](results/test_v2/weights.json) |

Both thresholds, and how to add up the dense probe's two scores, are in the [lock file](results/test_v3/lock.json). `scripts/v2_extract.py` saves a prompt's
activations on a GPU, and `scripts/test_v3_score.py` scores them.

## Follow-up experiments

- [Probe selection](results/probe_selection/README.md) compares dense settings and fold-local neuron selection.
- [Probe robustness](results/probe_robustness/README.md) covers benign rewrites, long inputs, and threshold drift.
- [Fresh holdout results](results/holdout/README.md) compare the two locked candidates with the original probes and Qwen3Guard-4B under the [holdout protocol](docs/holdout.md).
- [Second-round probes](results/probe_v2/README.md) add new training data, short windows and a hidden question. [Test v2](results/test_v2/README.md) scores them on a second holdout under its [protocol](docs/test-v2.md).
- [Third-round probes](results/test_v3/README.md) aim to reduce false alarms, and are scored on a third test under its [protocol](docs/test-v3.md).

## Setup

    uv sync
    hf auth login            # WildGuardMix is gated
    .venv/bin/python scripts/fetch_stackexchange.py
    .venv/bin/python scripts/build_data.py
    .venv/bin/python -m pytest

## GPU steps

`infra/start_worker.sh` starts a spot A100 on Vertex AI, and `infra/queue.sh <run> <name> "<command>"` sends it work.

Raw datasets and foundation model weights are stored separately. See `scripts/build_data.py` and `scripts/holdout_fetch.py` for sources.

## AI use

Claude Code (Anthropic) was used to plan the project, write and test the code, run the experiments, label the test tasks
and rewrites, and draft the documentation. Shankara Abbineni proposed the project, hand-labeled 200 prompts, reviewed Claude's labels, approved the
protocol, and is responsible for the results.

GPT-6.2 Sol in Codex ran the follow-up development experiments. Claude Opus 5.5 in Claude Code reviewed the
holdout protocol and implemented the evaluation. These follow-up runs were coordinated through T3 Code.

Gemini 4 Hydrogen in Antigravity audited 20 holdout labels. For the second and third rounds, Claude Opus 5.5 proposed and built the new probes and test
sets and labeled their attacks, and OpenAI's gpt-oss-safeguard-20b labeled the training prompts.
