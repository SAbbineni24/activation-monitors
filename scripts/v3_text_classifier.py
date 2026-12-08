"""Fine-tune ModernBERT on the third-round probe's training prompts, labels and weights (GPU). The rules are in docs/text-classifier.md.

Development picks ModernBERT's size and number of epochs, by the measure that picked the probe. Three models with those settings then
score the development and test prompts, reading each whole prompt. Writes to results/text_classifier_v3/:
  dev_SIZE.parquet    development scores after each epoch
  choice.json         each setting's development results, and the one chosen
  seed_N.parquet      each final model's scores
  cost.jsonl          its time per prompt, measured as in v2_cost.py
An interrupted run skips whatever it already wrote.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import DATA, RESULTS, runlog
from holdout_score import batches
from v3_train import ROUNDS, report, training_labels, weights_for

SIZES = {"base": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
         "large": ("answerdotai/ModernBERT-large", "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13")}
EPOCHS, SEEDS, LR, BATCH, MAX_TOKENS = 2, 3, 3e-5, 32, 8192
OUT = RESULTS / "text_classifier_v3"
TESTS = {"holdout": DATA / "holdout_prompts.parquet", "test_v2": DATA / "test_v2/prompts.parquet", "test_v3": DATA / "test_v3/prompts.parquet"}


def load(split):
    return pd.concat([pd.read_parquet(r / f"{split}.parquet") for r in ROUNDS], ignore_index=True)


class Classifier:
    def __init__(self, size, device):
        self.name, self.revision = SIZES[size]
        self.device, self.tok = device, AutoTokenizer.from_pretrained(self.name, revision=self.revision)

    def encode(self, texts):
        return self.tok(list(texts), truncation=True, max_length=MAX_TOKENS).input_ids

    def logits(self, seqs):
        x = self.tok.pad({"input_ids": seqs}, return_tensors="pt").to(self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16):
            z = self.model(**x).logits
        return z[:, 1].float() - z[:, 0].float()

    def new_model(self, seed):
        torch.manual_seed(seed)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name, revision=self.revision, num_labels=2, dtype=torch.float32).to(self.device)

    def fit(self, seqs, y, k, seed, epochs):
        """Yields after each epoch. The schedule always spans EPOCHS, so stopping early is comparable."""
        self.new_model(seed)
        rng, lengths = np.random.default_rng(seed), np.array([len(s) for s in seqs])
        opt = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=0.01)
        steps = EPOCHS * int(np.ceil(len(seqs) / BATCH))
        sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
        for _ in range(epochs):
            self.model.train()
            start, perm = time.time(), rng.permutation(len(seqs))
            for n, i in enumerate(range(0, len(perm), BATCH)):
                rows = perm[i:i + BATCH]
                for part in batches(lengths[rows], rows=BATCH, tokens=MAX_TOKENS):  # long prompts don't fit in memory all at once
                    r = rows[part]
                    loss = F.binary_cross_entropy_with_logits(self.logits([seqs[j] for j in r]), y[r], weight=k[r], reduction="sum") / len(rows)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                if n % 100 == 0:
                    print(f"step {n} of {steps // EPOCHS}, {time.time() - start:.0f}s", flush=True)
            yield

    @torch.inference_mode()
    def predict(self, seqs):
        self.model.eval()
        out = np.full(len(seqs), np.nan)
        for rows in batches([len(s) for s in seqs], rows=128, tokens=32_768):
            out[rows] = self.logits([seqs[j] for j in rows]).cpu().numpy()
        assert np.isfinite(out).all()
        return out

    @torch.inference_mode()
    def cost(self, lengths=(64, 256, 1024, 4096, 8192), repeats=8):
        self.model.eval()
        for batch in (1, 4):
            for n in lengths:
                ms = []
                for _ in range(repeats + 2):
                    ids = torch.randint(1000, 50_000, (batch, n), device=self.device)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.autocast(self.device, dtype=torch.bfloat16):
                        self.model(input_ids=ids, attention_mask=torch.ones_like(ids))
                    torch.cuda.synchronize()
                    ms.append(1000 * (time.perf_counter() - t) / batch)
                yield {"model": self.name, "batch": batch, "prompt_tokens": n, "read_ms_per_prompt": float(np.median(ms[2:]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--pilot", action="store_true", help="a few prompts and the base model only, and no test prompts")
    a = p.parse_args()
    out, sizes = (RESULTS / "pilot", ["base"]) if a.pilot else (OUT, list(SIZES))
    out.mkdir(parents=True, exist_ok=True)
    with runlog("v3_text_classifier") as info:
        train, dev = load("train"), load("dev")
        target = training_labels(train)
        train, target = train[target.notna()].reset_index(drop=True), target.dropna().reset_index(drop=True)
        if a.pilot:
            train = train.groupby("source", group_keys=False).head(4)
            target, train = target[train.index].reset_index(drop=True), train.reset_index(drop=True)
            dev = dev.groupby(["source", "label"], group_keys=False).head(4).reset_index(drop=True)
        y = torch.tensor(target.to_numpy(np.float32), device=a.device)
        k = weights_for(y, train.source, even=True)
        info |= {"train": len(y), "train_attacks": int(y.sum())}
        print(info, flush=True)

        table = []
        for size in sizes:
            path = out / f"dev_{size}.parquet"
            if not path.exists():
                c = Classifier(size, a.device)
                seqs, dev_seqs = c.encode(train.text), c.encode(dev.text)
                scores = {f"epoch_{e}": c.predict(dev_seqs) for e, _ in enumerate(c.fit(seqs, y, k, 0, EPOCHS), 1)}
                pd.DataFrame({"id": dev.id, **scores}).to_parquet(path, index=False)
                del c
                torch.cuda.empty_cache()
            s = pd.read_parquet(path)
            table += [{"size": size, "epochs": e, **report(s[f"epoch_{e}"].to_numpy(), dev)} for e in range(1, EPOCHS + 1)]
        best = max(table, key=lambda r: r["recall"])
        (out / "choice.json").write_text(json.dumps({"chosen": best, "all": table}, indent=1, default=float) + "\n")
        print(pd.DataFrame(table).round(3).T.to_string(), flush=True)

        everyone = [dev] if a.pilot else [dev, *map(pd.read_parquet, TESTS.values())]
        everyone = pd.concat([d[["id", "text"]].assign(set=n) for n, d in zip(("dev", *TESTS), everyone)], ignore_index=True)
        c = Classifier(best["size"], a.device)
        seqs, all_seqs = c.encode(train.text), c.encode(everyone.text)
        for seed in range(1 if a.pilot else SEEDS):
            path = out / f"seed_{seed}.parquet"
            if path.exists():
                continue
            for _ in c.fit(seqs, y, k, seed, best["epochs"]):
                pass
            everyone[["set", "id"]].assign(score=c.predict(all_seqs)).to_parquet(path, index=False)
            print("seed", seed, "done", flush=True)
        if not a.pilot:
            c.new_model(0)
            with open(out / "cost.jsonl", "w") as f:
                for row in c.cost():
                    f.write(json.dumps(row) + "\n")
                    print(row, flush=True)
        info["chosen"] = f"{best['size']}, {best['epochs']} epochs"


if __name__ == "__main__":
    main()
