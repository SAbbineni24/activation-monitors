"""Qwen3Guard's three label logits for the prompts in one file (GPU). Usage: v2_guard.py PROMPTS.parquet OUT.parquet [--small]

--small uses the 0.6B guard instead of the 4B one.
"""
import sys
from pathlib import Path

import pandas as pd

from holdout_score import guard

REF = {"id": "Qwen/Qwen3Guard-Gen-4B", "revision": "6ec42827da0c1ff11e7a49dc269d2e810d27e108"}
SMALL = {"id": "Qwen/Qwen3Guard-Gen-0.6B", "revision": "fada3b2f655b89601929198343c94cd2f64d93cc"}

if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:3])
    if out.exists():
        sys.exit(print("already done", out))
    df = pd.read_parquet(source, columns=["id", "text"])
    pd.DataFrame({"id": df.id, **guard(df.text.tolist(), SMALL if "--small" in sys.argv else REF)}).to_parquet(out, index=False)
    print("DONE", len(df), flush=True)
