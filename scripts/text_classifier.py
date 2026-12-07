"""Fine-tune ModernBERT-base on the probe's training rows (GPU): the fair "separate text model" comparison.

Uses the same five 80% samples as the probes and averages the five models' scores. The number of epochs is chosen
once, on the first seed, by tune AUROC. Writes results/text_classifier.parquet.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import RESULTS, load_prompts, runlog
from train_monitors import SEEDS, seed_rows

MODEL = "answerdotai/ModernBERT-base"
MAX_EPOCHS, LR, BATCH = 4, 3e-5, 32


def trainer(text: list[str], y: np.ndarray, train: np.ndarray, device: str):
    """Two functions: fit(seed, epochs) trains on that seed's 80% of the rows in `train`, and predict(model, rows) scores rows."""
    tok = AutoTokenizer.from_pretrained(MODEL)

    def encode(rows):
        return tok([text[r] for r in rows], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)

    @torch.inference_mode()
    def predict(model, rows):
        model.eval()
        rows = np.asarray(rows)
        order, out = rows[np.argsort([len(text[r]) for r in rows])], np.zeros(len(text))
        for i in range(0, len(order), 128):
            z = model(**encode(order[i:i + 128])).logits.float()
            out[order[i:i + 128]] = (z[:, 1] - z[:, 0]).cpu().numpy()
        return out[rows]

    def fit(seed, epochs):
        """Yields the model after each epoch. The schedule always spans MAX_EPOCHS, so stopping early is comparable."""
        torch.manual_seed(seed)
        rows, rng = seed_rows(train, seed), np.random.default_rng(seed)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        steps = MAX_EPOCHS * int(np.ceil(len(rows) / BATCH))
        sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(rows)
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]
                with torch.autocast(device, dtype=torch.bfloat16):
                    loss = model(**encode(b), labels=torch.tensor(y[b], device=device)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            yield model

    return fit, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    with runlog("text_classifier", model=MODEL) as info:
        df = load_prompts(a.limit)
        y, split, text = df.label.to_numpy(), df.split.to_numpy(), df.text.tolist()
        train, tune = np.flatnonzero(split == "train"), np.flatnonzero(split == "tune")
        fit, predict = trainer(text, y, train, a.device)
        pick = tune if len(tune) else np.flatnonzero(split == "val")
        aucs = [roc_auc_score(y[pick], predict(m, pick)) for m in fit(0, MAX_EPOCHS)]
        epochs = int(np.argmax(aucs)) + 1
        scores, everyone = np.zeros(len(df)), np.arange(len(df))
        for seed in range(SEEDS):
            for model in fit(seed, epochs):
                pass
            scores += predict(model, everyone) / SEEDS
        RESULTS.mkdir(exist_ok=True)
        pd.DataFrame({"id": df.id, "text_classifier": scores}).to_parquet(RESULTS / "text_classifier.parquet")
        info["tune_auroc_by_epoch"], info["epochs"] = [round(x, 4) for x in aucs], epochs


if __name__ == "__main__":
    main()
