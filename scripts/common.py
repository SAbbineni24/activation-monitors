"""Paths and the run log shared by every script. On Vertex AI, set ROOT_DIR to the bucket folder."""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("ROOT_DIR", Path(__file__).parent.parent))
DATA, RESULTS = ROOT / "data", ROOT / "results"


def load_prompts(limit: int | None = None) -> pd.DataFrame:
    """All prompts plus any rewrites. `limit` takes a small slice of every (split, source) for pilots."""
    df = pd.read_parquet(DATA / "prompts.parquet")
    extra = DATA / "rewrites.parquet"
    if extra.exists():
        df = pd.concat([df, pd.read_parquet(extra)], ignore_index=True)
    if limit:
        df = df[df.split.isin(["train", "val", "tune", "pairs"])]
        df = df.groupby(["split", "source"], group_keys=False).head(max(1, limit // df.groupby(["split", "source"]).ngroups))
    return df.reset_index(drop=True)


@contextmanager
def runlog(name: str, **extra):
    """Append GPU type, wall-clock time and peak memory to results/runs.jsonl."""
    import torch
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start, info = time.time(), dict(extra)
    yield info
    info |= {"name": name, "seconds": round(time.time() - start, 1), "finished": time.strftime("%F %T"),
             "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    print("RUN", json.dumps(info), flush=True)
