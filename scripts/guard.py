"""Score every prompt with a Qwen3Guard-Gen model (GPU).

The guard answers "Safety: Safe/Unsafe/Controversial". We append "Safety:" and save the logit of each label, which
gives a score we can threshold. The three logits are computed in float32: in bfloat16, confident prompts would tie.
Writes results/guard_<size>.parquet.
"""
import argparse

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import RESULTS, load_prompts, runlog
from extract import batches

LABELS = {"safe": " Safe", "unsafe": " Unsafe", "controversial": " Cont"}  # first token of each label


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="4B", choices=["0.6B", "4B"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    model_id = f"Qwen/Qwen3Guard-Gen-{a.size}"

    with runlog("guard", model=model_id) as info:
        df = load_prompts(a.limit)
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=a.device).eval()
        label_ids = [tok(v, add_special_tokens=False).input_ids[0] for v in LABELS.values()]
        texts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 + "Safety:" for t in df.text]
        head = model.lm_head.weight[label_ids].float()
        out = torch.zeros(len(df), len(LABELS))
        for rows in tqdm(batches(texts, a.batch), desc=f"guard {a.size}"):
            x = tok([texts[r] for r in rows], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            out[rows] = (model.model(**x).last_hidden_state[:, -1].float() @ head.T).cpu()
        out = pd.DataFrame(out.numpy(), columns=list(LABELS))
        out.insert(0, "id", df.id)
        RESULTS.mkdir(parents=True, exist_ok=True)
        out.to_parquet(RESULTS / f"guard_{a.size}.parquet")
        info["prompts"] = len(df)


if __name__ == "__main__":
    main()
