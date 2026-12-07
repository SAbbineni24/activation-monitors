"""Does fine-tuning Qwen3-8B break the frozen probes? (GPU, the second half of H4)

  --step train  QLoRA on Dolly-15k: ordinary instructions, nothing about security. Saves the adapter in --adapter.
  --step score  score validation and test prompts with the frozen probes on 4-bit Qwen3-8B plus that adapter, into
                results/qlora_{seed}.parquet. The comparison is nf4.py's scores: the same model without the adapter.
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from common import DATA, RESULTS, load_prompts, runlog
from extract import Extractor, batches, load_model

MODEL = "Qwen/Qwen3-8B"
RANK, LR, BATCH, MAX_TOKENS, N_EVAL = 16, 2e-4, 16, 512, 320


def dolly(tok) -> list[tuple[list[int], int]]:
    """(token ids, length of the prompt part) for each example that fits."""
    from huggingface_hub import hf_hub_download
    out = []
    for line in open(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")):
        r = json.loads(line)
        user = r["instruction"] + ("\n\n" + r["context"] if r["context"] else "")
        prompt = tok(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False), add_special_tokens=False).input_ids
        ids = prompt + tok(r["response"] + "<|im_end|>\n", add_special_tokens=False).input_ids
        if len(ids) <= MAX_TOKENS:
            out.append((ids, len(prompt)))
    random.Random(0).shuffle(out)
    return out


def train(seed: int, adapter: str, limit: int | None):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    with runlog("qlora_train", model=MODEL, seed=seed) as info:
        tok = AutoTokenizer.from_pretrained(MODEL)
        data = dolly(tok)
        held_out, data = data[:N_EVAL], data[N_EVAL:][:limit]
        model = prepare_model_for_kbit_training(load_model(MODEL, "cuda", quant4=True), gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.manual_seed(seed)
        names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, target_modules=names, task_type="CAUSAL_LM"))

        def loss(rows):  # on the answers only
            width = max(len(ids) for ids, _ in rows)
            ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in rows], device="cuda")
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in rows], device="cuda")
            labels = torch.tensor([[-100] * p + x[p:] + [-100] * (width - len(x)) for x, p in rows], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss

        @torch.no_grad()
        def held_out_loss():
            model.eval()
            return float(np.mean([loss(held_out[i:i + BATCH]).item() for i in range(0, N_EVAL, BATCH)]))

        info["loss_before"] = held_out_loss()
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]))  # batches of similar length, in random order
        groups = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        random.Random(seed).shuffle(groups)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
        sched = get_cosine_schedule_with_warmup(opt, len(groups) // 20, len(groups))
        model.train()
        for g in tqdm(groups, mininterval=30):
            loss([data[i] for i in g]).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        info["loss_after"], info["examples"] = held_out_loss(), len(data)
        model.save_pretrained(adapter)


def score(seed: int, adapter: str, limit: int | None):
    with runlog("qlora_score", model=MODEL, seed=seed):
        df = load_prompts()
        df = df[df.split.isin(["val", "test"])].reset_index(drop=True)[:limit]
        probes = np.load(RESULTS / "probes.npz")
        assert json.load(open(RESULTS / "tuning.json"))["dense"]["pool"] == "mean"
        chosen = np.load(DATA / "activations/neuron_ids.npy")[probes["neuron_columns"]]
        ex = Extractor(MODEL, "cuda", quant4=True, adapter=adapter)
        X, N = np.zeros((len(df), ex.model.config.hidden_size), np.float32), np.zeros((len(df), len(chosen)), np.float32)
        for rows in tqdm(batches(df.text.tolist(), 16), mininterval=30):
            mean, _, neurons = ex.forward([df.text[r] for r in rows])
            X[rows], N[rows] = mean[:, int(probes["dense_layer"])].cpu(), neurons[:, chosen[:, 0], chosen[:, 1]].cpu()
        score = lambda A, w: A @ w[:-1] + w[-1]
        pd.DataFrame({"id": df.id, "dense": score(X, probes["dense"]), "neurons_32": score(N, probes["neurons"])}).to_parquet(RESULTS / f"qlora_{seed}.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["train", "score"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adapter", default="/tmp/qlora")
    p.add_argument("--limit", type=int, help="examples, for a pilot")
    a = p.parse_args()
    {"train": train, "score": score}[a.step](a.seed, f"{a.adapter}/{a.seed}", a.limit)
