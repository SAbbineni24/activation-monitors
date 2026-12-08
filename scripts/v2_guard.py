"""Qwen3Guard-4B's three label logits for the prompts in one file (GPU). Usage: v2_guard.py PROMPTS.parquet OUT.parquet"""
import sys
from pathlib import Path

import pandas as pd

from holdout_score import guard

REF = {"id": "Qwen/Qwen3Guard-Gen-4B", "revision": "6ec42827da0c1ff11e7a49dc269d2e810d27e108"}

if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:3])
    if out.exists():
        sys.exit(print("already done", out))
    df = pd.read_parquet(source, columns=["id", "text"])
    pd.DataFrame({"id": df.id, **guard(df.text.tolist(), REF)}).to_parquet(out, index=False)
    print("DONE", len(df), flush=True)
