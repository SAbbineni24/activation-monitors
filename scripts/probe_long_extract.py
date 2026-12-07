"""Save sparse neuron means and window means on long development prompts."""

import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from common import DATA, RESULTS
from extract import MARK, MAX_USER_TOKENS, batches, load_model


SPAN, STRIDE, MAX_LENGTH = 32, 16, 1536


def span_means(features):
    """Average overlapping fixed-width windows, including the final complete window."""
    last_start = max(len(features) - SPAN, 0)
    starts = sorted(set(range(0, last_start + 1, STRIDE)) | {last_start})
    return np.stack([features[i:i + SPAN].mean(0) for i in starts])


@torch.inference_mode()
def run(batch_size):
    df = pd.read_parquet(DATA / "probe_long.parquet")
    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = load_model(model_id, "cuda")
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": MARK}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    pre, post = (tokenizer(t, add_special_tokens=False).input_ids for t in template.split(MARK))
    users = tokenizer(df.text.tolist(), add_special_tokens=False).input_ids
    lengths = np.array([len(u) for u in users])
    if (lengths > MAX_LENGTH).any():
        print(f"Excluded {sum(lengths > MAX_LENGTH)} rows over {MAX_LENGTH} user tokens.", flush=True)
    take = np.flatnonzero(lengths <= MAX_LENGTH)
    columns = np.load(RESULTS / "probes.npz")["neuron_columns"]
    neurons = np.load(DATA / "activations/neuron_ids.npy")[columns]
    values = {}

    for layer in np.unique(neurons[:, 0]):
        positions = np.flatnonzero(neurons[:, 0] == layer)
        indices = torch.as_tensor(neurons[positions, 1], device="cuda")

        def read(_, args, *, layer=layer, positions=positions, indices=indices):
            values[layer] = (positions, args[0].index_select(-1, indices).float())

        model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(read)

    def token_features(user_lists):
        sequences = [pre + u + post for u in user_lists]
        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, sequence in enumerate(sequences):
            ids[i, -len(sequence):] = torch.tensor(sequence)
            mask[i, -len(sequence):] = 1
        model.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False)
        features = torch.empty((len(ids), width, len(neurons)), device="cuda")
        for positions, block in values.values():
            features[:, :, positions.tolist()] = block
        return [features[i, width - len(sequence) + len(pre):width - len(post)].cpu().numpy()
                for i, sequence in enumerate(sequences)]

    full = np.zeros((len(df), len(neurons)), np.float32)
    capped = np.zeros_like(full)
    spans = np.full((len(df), MAX_LENGTH // STRIDE + 1, len(neurons)), np.nan, np.float32)
    for group in tqdm(batches(df.text.iloc[take].tolist(), batch_size), desc="Long prompt activations"):
        rows = take[group]
        for row, tokens in zip(rows, token_features([users[i] for i in rows])):
            full[row] = capped[row] = tokens.mean(0)
            means = span_means(tokens)
            spans[row, :len(means)] = means
        clipped = rows[lengths[rows] > MAX_USER_TOKENS]
        if len(clipped):
            for row, tokens in zip(clipped, token_features([users[i][:MAX_USER_TOKENS] for i in clipped])):
                capped[row] = tokens.mean(0)

    path = DATA / "probe_long_activations.npz"
    np.savez_compressed(path, ids=df.id.to_numpy(dtype=str)[take], lengths=lengths[take], full=full[take],
                        capped=capped[take], spans=spans[take])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    run(parser.parse_args().batch)
