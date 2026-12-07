"""How each monitor's cost grows with prompt length (GPU). Writes one JSON line per model, batch size and length.

For Qwen3-8B, times reading the prompt, then the hidden question of v2_extract.py continuing from the prompt's cache. For
Qwen3Guard-4B, times reading the prompt inside its own template. Same GPU, same library, no generation. A probe's own arithmetic
is under 0.1 ms (results/latency.jsonl).
"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from v2_extract import MODEL, QUESTIONS, REVISION
from v2_guard import REF

LENGTHS, REPEATS = (64, 256, 1024, 4096, 8192), 8


@torch.inference_mode()
def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t), out


def main(path):
    for name, revision in ((MODEL, REVISION), (REF["id"], REF["revision"])):
        tok = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()
        extra = len(tok.apply_chat_template([{"role": "user", "content": ""}], tokenize=True, add_generation_prompt=True, return_dict=False))
        question = tok(f"<|im_end|>\n<|im_start|>user\n{QUESTIONS['ask']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
        for batch in (1, 4):
            for n in LENGTHS:
                read, ask = [], []
                for r in range(REPEATS + 2):
                    ids = torch.randint(1000, 100_000, (batch, n + extra), device="cuda")
                    ms, out = timed(lambda: model.model(input_ids=ids, use_cache=True, past_key_values=DynamicCache()))
                    if name == MODEL:
                        q = torch.tensor([question] * batch, device="cuda")
                        more, _ = timed(lambda: model.model(input_ids=q, past_key_values=out.past_key_values, use_cache=True))
                        ask.append(more)
                    read.append(ms)
                row = {"model": name, "batch": batch, "prompt_tokens": n, "template_tokens": extra, "read_ms_per_prompt": float(np.median(read[2:])) / batch}
                if ask:
                    row |= {"question_tokens": len(question), "question_ms_per_prompt": float(np.median(ask[2:])) / batch}
                with open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
