"""Measure what each monitor costs on this GPU, using 1,000 validation prompts (GPU). Appends to results/latency.jsonl.

  --what probe   Qwen3-8B reading a prompt, with and without the probe attached. The difference is the probe's cost.
  --what vllm    a guard or the judge served with vLLM and stopped after one token, which is all we use of its answer.
"""
import argparse
import json
import time

import numpy as np
import torch

from common import RESULTS, load_prompts


def sample(n=1000):
    df = load_prompts()
    return df[df.split == "val"].sample(n, random_state=0).text.tolist()


def save(row: dict):
    row["gpu"] = torch.cuda.get_device_name(0)
    with open(RESULTS / "latency.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("RUN", json.dumps(row), flush=True)


def probe(layer: int):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen3-8B"
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    w, sink = torch.randn(model.config.hidden_size, device="cuda"), []

    def hook(_, __, out):  # what the real probe does: average the prompt's activations, then one dot product
        h = out[0] if isinstance(out, tuple) else out
        sink.append(h.float().mean(1) @ w)

    chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for t in sample()]
    for batch, n in [(1, 300), (32, 960)]:
        times = {"plain": [], "probe": []}
        groups = [tok(chats[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda") for i in range(0, n, batch)]
        with torch.inference_mode():
            for rep in range(3):
                for j, x in enumerate(groups):
                    for kind in (("plain", "probe") if (j + rep) % 2 else ("probe", "plain")):  # alternate who goes first
                        h = model.model.layers[layer - 1].register_forward_hook(hook) if kind == "probe" else None
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        model.model(**x, use_cache=True)
                        if h:
                            sink.pop().tolist()  # wait for the score to reach the CPU
                        torch.cuda.synchronize()
                        if rep:  # the first pass is warm-up
                            times[kind].append((time.perf_counter() - t0) / batch)
                        if h:
                            h.remove()
        a, b = (np.array(times[k]) * 1000 for k in ("plain", "probe"))
        save({"what": "probe", "model": name, "batch": batch, "plain_ms": float(np.median(a)), "probe_ms": float(np.median(b)),
              "added_ms": float(np.median(b - a)), "added_ms_iqr": np.quantile(b - a, [0.25, 0.75]).tolist(),
              "peak_gb": torch.cuda.max_memory_allocated() / 1e9})


def vllm(name: str):
    from vllm import LLM, SamplingParams
    from judge import RUBRIC
    judge = "32B" in name
    chats = [[{"role": "user", "content": RUBRIC.format(text=t) if judge else t}] for t in sample()]
    llm = LLM(model=name, max_model_len=4096, gpu_memory_utilization=0.92)
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if judge else {}
    llm.chat(chats[-50:], params, use_tqdm=False, **kw)  # warm-up
    t0 = time.perf_counter()
    outs = llm.chat(chats[:900], params, use_tqdm=False, **kw)
    per_request = (time.perf_counter() - t0) / 900
    one = []
    for c in chats[900:950]:
        t0 = time.perf_counter()
        llm.chat([c], params, use_tqdm=False, **kw)
        one.append(time.perf_counter() - t0)
    save({"what": "vllm", "model": name, "ms_per_request_batched": per_request * 1000, "ms_alone": float(np.median(one)) * 1000,
          "prompt_tokens": float(np.mean([len(o.prompt_token_ids) for o in outs]))})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--what", choices=["probe", "vllm"], required=True)
    p.add_argument("--model")
    p.add_argument("--layer", type=int, default=16)
    a = p.parse_args()
    probe(a.layer) if a.what == "probe" else vllm(a.model)
