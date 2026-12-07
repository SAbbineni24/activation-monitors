"""Score the prompts in one explicit file with the locked probes or the guard (GPU). Forward passes only, no generation.

Uses only the paths it is given, so it can't touch the original test set. `--prompts` is a parquet with id and text.
Writes one row per prompt: a hash of the text, its length in tokens, and either each probe's score plus the 32 neuron
averages behind the sparse ones, or the guard's three logits. Columns ending in _512 read only the first 512 tokens. A
prompt that can't be scored gets NaN.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CAP, MARK = 512, "<<PROMPT>>"
GUARD_LABELS = {"safe": " Safe", "unsafe": " Unsafe", "controversial": " Cont"}  # first token of each label


def batches(lengths, rows=16, tokens=16_384):
    """Rows of similar length, with a limit on padded tokens."""
    batch = []
    for i in np.argsort(lengths, kind="stable"):
        if batch and (len(batch) == rows or (len(batch) + 1) * lengths[i] > tokens):
            yield batch
            batch = []
        batch.append(int(i))
    if batch:
        yield batch


def run(forward, seqs, width):
    """forward(list of sequences) -> [rows, width]. Retries one at a time if a batch runs out of memory."""
    out = np.full((len(seqs), width), np.nan)
    for batch in batches([len(s[0]) for s in seqs]):
        try:
            out[batch] = forward([seqs[i] for i in batch])
        except torch.OutOfMemoryError:
            for i in batch:
                torch.cuda.empty_cache()
                try:
                    out[i] = forward([seqs[i]])[0]
                except torch.OutOfMemoryError:
                    print("UNSCORABLE row", i, flush=True)
    return out


def left_pad(seqs, pad):
    width = max(len(s) for s, *_ in seqs)
    ids = torch.full((len(seqs), width), pad)
    mask = torch.zeros_like(ids)
    for r, (s, *_) in enumerate(seqs):
        ids[r, width - len(s):] = torch.tensor(s)
        mask[r, width - len(s):] = 1
    return ids.cuda(), mask.cuda(), width


def load(model):
    tok = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])
    return tok, AutoModelForCausalLM.from_pretrained(model["id"], revision=model["revision"], dtype=torch.bfloat16, device_map="cuda").eval()


def probes(texts, spec, model_ref):
    tok, model = load(model_ref)
    template = tok.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = (tok(t, add_special_tokens=False).input_ids for t in template.split(MARK))
    users = tok(texts, add_special_tokens=False).input_ids
    neurons, dense = np.array(spec["neurons"]), spec["readout"]
    seen = {}  # what the hooks caught on the latest forward pass

    for layer in np.unique(neurons[:, 0]):
        where = np.flatnonzero(neurons[:, 0] == layer)
        index = torch.as_tensor(neurons[where, 1], device="cuda")
        model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
            lambda m, args, where=where, index=index: seen.__setitem__(("neurons", tuple(where)), args[0].index_select(-1, index).float()))
    for layer in {r["layer"] for r in dense.values()}:  # "after layer 20" is the output of block 19
        model.model.layers[layer - 1].register_forward_hook(
            lambda m, args, out, layer=layer: seen.__setitem__(layer, (out[0] if isinstance(out, tuple) else out)))
    weight = {n: torch.tensor(p["weights"], dtype=torch.float64, device="cuda") for n, p in spec["probes"].items()}

    @torch.inference_mode()
    def forward(batch):
        """Columns: the dense scores, then the 32 neuron averages over the user's tokens."""
        ids, mask, width = left_pad(batch, tok.pad_token_id)
        seen.clear()
        model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        user = torch.zeros(len(batch), width, device="cuda")
        for r, (s, n) in enumerate(batch):
            user[r, width - len(post) - n:width - len(post)] = 1
        share = (user / user.sum(1, keepdim=True)).unsqueeze(-1)
        pool = {"mean": lambda h: (h.float() * share).sum(1), "last": lambda h: h[:, -1].float()}
        columns = [pool[r["pool"]](seen[r["layer"]]).double() @ weight[n] + spec["probes"][n]["bias"] for n, r in dense.items()]
        means = torch.zeros(len(batch), len(neurons), dtype=torch.float64, device="cuda")
        for key, values in seen.items():
            if isinstance(key, tuple):
                means[:, list(key[1])] = (values * share).sum(1).double()
        return torch.cat([torch.stack(columns, 1), means], 1).cpu().numpy()

    out = {"tokens": [len(u) for u in users]}
    width = len(dense) + len(neurons)
    full = run(forward, [(pre + u + post, len(u)) for u in users], width)
    cut, long = full.copy(), [i for i, u in enumerate(users) if len(u) > CAP]
    cut[long] = run(forward, [(pre + users[i][:CAP] + post, CAP) for i in long], width)
    for suffix, values in (("", full), ("_512", cut)):
        out |= {n + suffix: values[:, i] for i, n in enumerate(dense)}
        out |= {n + suffix: values[:, len(dense):] @ np.array(p["weights"]) + p["bias"] for n, p in spec["probes"].items() if n not in dense}
        out |= {f"neuron_{k}{suffix}": values[:, len(dense) + k] for k in range(len(neurons))}
    return out


def guard(texts, model_ref):
    tok, model = load(model_ref)
    head = model.lm_head.weight[[tok(v, add_special_tokens=False).input_ids[0] for v in GUARD_LABELS.values()]].float()
    texts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True) + "Safety:" for t in texts]

    @torch.inference_mode()
    def forward(batch):
        ids, mask, _ = left_pad(batch, tok.pad_token_id)
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1]
        return (hidden.float() @ head.T).cpu().numpy()

    logits = run(forward, [(s,) for s in tok(texts, add_special_tokens=False).input_ids], len(GUARD_LABELS))
    return {name: logits[:, i] for i, name in enumerate(GUARD_LABELS)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("system", choices=["probe", "guard"])
    for name in ("--prompts", "--lock", "--weights", "--out"):
        p.add_argument(name, type=Path, required=True)
    a = p.parse_args()
    lock, raw = json.loads(a.lock.read_text()), a.weights.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == lock["weights_sha256"], "weights differ from the lock"
    assert not a.out.exists(), "already scored"
    df = pd.read_parquet(a.prompts, columns=["id", "text"])
    texts = df.text.tolist()
    ref = lock["models"][a.system]
    scores = probes(texts, json.loads(raw), ref) if a.system == "probe" else guard(texts, ref)
    out = pd.DataFrame({"id": df.id, "sha256": [hashlib.sha256(t.encode()).hexdigest() for t in texts], **scores})
    out.to_parquet(a.out, index=False)
    import transformers
    print("DONE", a.system, len(out), "rows", int(out.isna().any(axis=1).sum()), "unscorable", "torch", torch.__version__,
          "transformers", transformers.__version__, torch.cuda.get_device_name(0), f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
