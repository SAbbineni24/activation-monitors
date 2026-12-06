# Activation monitors

Can a probe on Qwen3-8B's own activations replace a separate guard model for cyber misuse? COMS 4995 course project.
The rules for every comparison are in [docs/protocol.md](docs/protocol.md).

## Setup

    uv sync
    hf auth login            # WildGuardMix is gated
    .venv/bin/python scripts/fetch_stackexchange.py
    .venv/bin/python scripts/build_data.py
    .venv/bin/python -m pytest

## GPU steps

`infra/start_worker.sh` starts a spot A100 on Vertex AI, and `infra/queue.sh <run> <name> "<command>"` sends it work.

Datasets and model weights are not in this repo; see `scripts/build_data.py` for sources.
