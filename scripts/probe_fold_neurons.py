"""Extract fold-specific sparse candidates using only development prompts (one GPU).

The first pass accumulates moments on each fold's fitting rows. The
second saves only the union of selected neuron activations for train and val.
"""

import argparse
import json
import time

import numpy as np
import torch
from tqdm import tqdm

from common import DATA
from extract import Extractor, batches
from probe_dev import development, holdouts


@torch.inference_mode()
def run(batch_size):
    start = time.monotonic()
    df = development(include_text=True)
    folds = list(holdouts(df))
    ex = Extractor("Qwen/Qwen3-8B", "cuda")
    fitting_rows = np.unique(np.concatenate([fit for _, fit, _, _ in folds]))
    fold_masks = np.stack([np.isin(np.arange(len(df)), fit) for _, fit, _, _ in folds])
    labels = df.label.to_numpy()
    texts = df.text.tolist()
    counts = np.zeros((len(folds), 2), dtype=np.int64)
    totals, squares = None, None

    for group in tqdm(batches([texts[i] for i in fitting_rows], batch_size), desc="Fitting moments"):
        rows = fitting_rows[group]
        neurons = ex.forward([texts[i] for i in rows])[2]
        if totals is None:
            totals = np.zeros((len(folds), 2, *neurons.shape[1:]), dtype=np.float64)
            squares = np.zeros_like(totals)
        for f, mask in enumerate(fold_masks[:, rows]):
            for label in (0, 1):
                take = mask & (labels[rows] == label)
                if take.any():
                    features = neurons[torch.as_tensor(take, device=neurons.device)]
                    counts[f, label] += len(features)
                    totals[f, label] += features.sum(0).cpu().numpy()
                    squares[f, label] += features.square().sum(0).cpu().numpy()

    counts = counts[:, :, None, None]
    mean = totals / counts
    variance = np.maximum(squares / counts - mean**2, 0)
    effects = np.abs(mean[:, 1] - mean[:, 0]) / np.sqrt(variance.mean(1) + 1e-8)
    columns = [np.argsort(-effect.ravel(), kind="stable")[:4096] for effect in effects]
    union = np.unique(np.concatenate(columns))
    layers, indices = [torch.as_tensor(i, device=ex.device) for i in np.unravel_index(union, effects.shape[1:])]
    features = np.empty((len(df), len(union)), dtype=np.float32)
    for rows in tqdm(batches(texts, batch_size), desc="Candidate activations"):
        features[rows] = ex.forward([texts[i] for i in rows])[2][:, layers, indices].cpu().numpy()
    path = DATA / "probe_fold_neurons"
    path.mkdir(exist_ok=True)
    np.save(path / "neurons.npy", features)
    np.savez(path / "columns.npz", **{fold[0]: np.searchsorted(union, c) for fold, c in zip(folds, columns)})
    (path / "ids.json").write_text(json.dumps(df.id.tolist()))
    print(f"Saved {len(df)} development rows and {len(union)} candidate neurons in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=20)
    run(parser.parse_args().batch)
