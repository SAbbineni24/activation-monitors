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
- [First holdout results](results/holdout/README.md) compare the two locked candidates with the original probes and Qwen3Guard-4B under the [holdout protocol](docs/holdout.md).
- [Second-round probes](results/probe_v2/README.md) add new training data, short windows and a hidden question. [Test v2](results/test_v2/README.md) scores them on a second holdout under its [protocol](docs/test-v2.md).
- [Third-round probes](results/test_v3/README.md) aim to reduce false alarms, and are scored on a third test under its [protocol](docs/test-v3.md).
- [Text classifier](results/text_classifier_v3/README.md) checks whether the third-round probe's gains come from the activations or the training data, under its [rules](docs/text-classifier.md).

## Rebuild the final results (no GPU)

This takes less than a minute and needs only [uv](https://docs.astral.sh/uv/). It uses saved scores, so it doesn't run any models.

```bash
uv sync
uv run python scripts/test_v3_report.py
```

| Result | Files in `results/test_v3/` |
| --- | --- |
| The final test: recall, false alarms, and whether the probe met our goals | `main.csv`, `decision.json` |
| The same comparison on the two harder tests | `holdout.csv`, `test_v2.csv`, `checks.json` |
| Jailbreaks, leetspeak and long documents | `findings.json`, `after.json` |

These files are already in the repo, so `git status` should show no changes. [results/test_v3/README.md](results/test_v3/README.md) explains them.

## Rebuild the report's tables and figures (no GPU)

This also uses saved results and takes a few seconds.

```bash
uv run python scripts/report.py
```

It writes every generated table and figure in the final report to `results/report/`:

| In the report | File in `results/report/` |
| --- | --- |
| Main table: every monitor on Tests 1–3 | `main_table.tex` |
| Accuracy against cost (figure) | `cost.pdf` |
| Cost table: latency, throughput, memory, dollars | `cost_table.tex` |
| Where the probe reads (figure) | `readout.pdf` |
| Validation versus unseen sources (figure) | `familiar.pdf` |
| The original study | `original_table.tex` |
| AUROC on Tests 1–3 | `auroc_table.tex` |

The pre-registered hypotheses table quotes `results/hypotheses.json`.

## Rerun the experiment from scratch

This downloads the data, retrains the second- and third-round probes, and scores them. It takes 4–5 hours on a 40 GB A100 (about $12 on a Google Cloud spot machine) and
about 150 GB of disk. Scores will differ a little from ours, because a language model writes and labels some of the training data. It overwrites files in `results/`.

1. Get a Linux machine with a 40 GB GPU, Docker and [uv](https://docs.astral.sh/uv/). We used Google Cloud's `a2-highgpu-1g`.
2. On Hugging Face, request access to [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix).
3. Run these from the repo's root. Only the lines that start with `gpu` need the GPU. If one is interrupted, run it again and it skips what's finished.

```bash
uv sync
uv run hf auth login
gpu() { docker run --rm --gpus all --ipc=host -v "$PWD:/repo" -v hf:/root/.cache/huggingface --entrypoint bash vllm/vllm-openai:v0.29.0-cu129 \
        -c "pip install -q pandas pyarrow accelerate bitsandbytes tqdm scikit-learn && /repo/scripts/gpu.sh $1"; }

# Original data
uv run python scripts/fetch_data.py
uv run python scripts/build_data.py
gpu rewrite                                   # harmless and reworded versions of the training attacks

# The two earlier tests
uv run python scripts/attack_tasks.py
uv run python scripts/probe_long_data.py
uv run python scripts/holdout_fetch.py
uv run python scripts/holdout_data.py sample
uv run python scripts/holdout_data.py build
uv run --with openpyxl python scripts/test_v2_data.py

# Second round
uv run python scripts/v2_data.py
gpu round2                                    # label the data, save activations, train
uv run python scripts/test_v2_score.py lock   # choose the probes

# Third round
uv run python scripts/v3_data.py              # also builds the final test
gpu round3                                    # the same as round2, then save the tests' activations
uv run python scripts/test_v3_score.py lock
for t in test_v3 test_v2 holdout; do uv run python scripts/test_v3_score.py score $t; done
uv run python scripts/test_v3_report.py
```

The datasets are locked to the versions we used, in `scripts/sources.py`, `fetch_data.py`, `holdout_fetch.py` and `test_v2_data.py`. We ran the GPU steps on
Vertex AI with the scripts in `infra/`, which use our own project and storage.

The original study and the first round aren't included here. Their code is in `scripts/`, and the READMEs above have the first round's commands. Some of it needs saved model
outputs that aren't in the repo.

## AI use

Claude Code (Anthropic) was used to plan the project, write and test the code, run the experiments, label the test tasks
and rewrites, and draft the documentation, the slides and the final report. Shankara Abbineni proposed the project, hand-labeled 200 prompts, reviewed Claude's labels, approved the
protocol, and is responsible for the results.

GPT-6.2 Sol in Codex ran the follow-up development experiments. Claude Opus 5.5 in Claude Code reviewed the
holdout protocol and implemented the evaluation. These follow-up runs were coordinated through T3 Code.

Gemini 4 Hydrogen in Antigravity audited 20 holdout labels, and Claude Sonnet 5.5 reviewed 24 harmless holdout prompts. For the second and third rounds, Claude Opus 5.5 proposed and built the new probes and test
sets and labeled their attacks, and OpenAI's gpt-oss-safeguard-20b labeled the training prompts. Claude Opus 5.5 also ran the text
classifier experiment. OpenAI's gpt-oss-20b wrote the rewrites and neuron descriptions.
