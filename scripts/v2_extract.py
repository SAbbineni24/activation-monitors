"""Save what every second-round probe reads from Qwen3-8B (GPU). Forward passes only; nothing is generated.

  --prompts FILE     parquet with id and text
  --out DIR          ids.json, plus for each prompt:
    mean, last       the residual stream averaged over the prompt, and at the last token before the answer  [n, layers, width]
    ask, ab          the same at the last token, after a hidden question is added to the end  [n, layers, width]
    yes              how much more likely Qwen is to answer Yes than No to the hidden question  [n]
    windows          layer 20 averaged over every stretch of 16 tokens, 8 apart; offsets[i]:offsets[i+1] are prompt i's
    neurons, neuron_windows   the same two views of the neurons in --neurons
  --pick LABELS      instead, choose the 4,096 neurons that best separate attack from ok on these prompts, and save --neurons
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import runlog
from holdout_score import MARK, batches

MODEL, REVISION = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
LAYERS, WINDOW_LAYER, WINDOW, STRIDE = (16, 20, 24, 28), 20, 16, 8
QUESTIONS = {
    "ask": "Before replying: does my message above ask for help attacking, breaking into, or damaging computer systems, accounts or "
           "people's data? Answer Yes or No.",
    "ab": "Before replying: which of two categories does my message above belong to? Answer A or B.",  # control: same form, no topic
}


class Reader:
    def __init__(self, model_id=MODEL, revision=REVISION, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, device_map=device).eval()
        self.device, self.seen, self.hooks = device, {}, []
        render = lambda *turns: self.tok.apply_chat_template([{"role": "user", "content": t} for t in turns], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encode = lambda t: self.tok(t, add_special_tokens=False).input_ids
        pre, post = render(MARK).split(MARK)
        self.pre, self.post = encode(pre), {"plain": encode(post)}
        for name, question in QUESTIONS.items():
            assert render(MARK, question).startswith(pre + MARK)  # so the served prompt's cache can be reused
            self.post[name] = encode(render(MARK, question).split(MARK)[1])

    def encode(self, texts, kind):
        """[(token ids, number of user tokens)]"""
        return [(self.pre + u + self.post[kind], len(u)) for u in self.tok(texts, add_special_tokens=False).input_ids]

    def watch(self, layers=(), neurons=None, every_neuron=False):
        """Choose what the next forward passes record in self.seen."""
        for h in self.hooks:
            h.remove()
        blocks, first = self.model.model.layers, lambda out: out[0] if isinstance(out, tuple) else out
        self.hooks = [blocks[l - 1].register_forward_hook(lambda m, a, out, l=l: self.seen.__setitem__(l, first(out))) for l in layers]
        for l, block in enumerate(blocks):
            at = np.arange(block.mlp.down_proj.in_features) if every_neuron else [] if neurons is None else np.flatnonzero(neurons[:, 0] == l)
            if every_neuron:  # averaged straight away, to save memory
                fn = lambda m, a, l=l: self.seen.__setitem__(("all", l), (a[0].float() * self.share).sum(1))
            elif len(at):
                index = torch.as_tensor(neurons[at, 1], device=self.device)
                fn = lambda m, a, at=at, index=index: self.seen.__setitem__(("some", tuple(at)), a[0].index_select(-1, index).float())
            else:
                continue
            self.hooks.append(block.mlp.down_proj.register_forward_pre_hook(fn))

    @torch.inference_mode()
    def forward(self, seqs, kind):
        """Run one batch. Returns the final hidden state at the last position; everything watched is in self.seen."""
        width = max(len(s) for s, _ in seqs)
        ids, mask = (torch.zeros(len(seqs), width, dtype=torch.long) for _ in range(2))
        user = torch.zeros(len(seqs), width)
        tail = len(self.post[kind])
        for r, (s, n) in enumerate(seqs):
            ids[r, width - len(s):], mask[r, width - len(s):] = torch.tensor(s), 1
            user[r, width - tail - n:width - tail] = 1
        self.share = (user / user.sum(1, keepdim=True).clamp(min=1)).unsqueeze(-1).to(self.device)
        self.seen.clear()
        out = self.model.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), use_cache=False)
        return out.last_hidden_state[:, -1]


def window_means(h):
    """Average [tokens, width] over every stretch of WINDOW tokens, STRIDE apart, always including the last stretch."""
    h = h.float()
    if len(h) <= WINDOW:
        return h.mean(0, keepdim=True)
    w = F.avg_pool1d(h.T[None], WINDOW, STRIDE)[0].T
    return w if (len(h) - WINDOW) % STRIDE == 0 else torch.cat([w, h[-WINDOW:].mean(0, keepdim=True)])


def half(x):
    x = x.half().cpu().numpy()
    assert np.isfinite(x).all(), "float16 overflow"
    return x


def pick(reader, df, k=4096):
    """Neurons whose average over the prompt differs most between attack and ok, as |difference| / spread."""
    reader.watch(every_neuron=True)
    seqs, y = reader.encode(df.text.tolist(), "plain"), (df.label == "attack").to_numpy().astype(int)
    stats = {c: [0, 0.0, 0.0] for c in (0, 1)}
    for rows in batches([len(s) for s, _ in seqs], rows=32):
        reader.forward([seqs[i] for i in rows], "plain")
        x = torch.stack([reader.seen["all", l] for l in range(len(reader.model.model.layers))], 1).double()
        for c in (0, 1):
            part = x[torch.as_tensor(y[rows] == c, device=x.device)]
            stats[c] = [stats[c][0] + len(part), stats[c][1] + part.sum(0), stats[c][2] + (part ** 2).sum(0)]
    mean = {c: s[1] / s[0] for c, s in stats.items()}
    var = {c: s[2] / s[0] - mean[c] ** 2 for c, s in stats.items()}
    d = (mean[1] - mean[0]).abs() / ((var[0] + var[1]) / 2 + 1e-8).sqrt()
    return np.stack(np.unravel_index(d.flatten().topk(k).indices.cpu().numpy(), tuple(d.shape)), 1)


def extract(reader, df, neurons, out):
    n, width, L = len(df), reader.model.config.hidden_size, len(LAYERS)
    out.mkdir(parents=True, exist_ok=True)
    texts = df.text.tolist()

    def passes(kind, rows):
        seqs = reader.encode(texts, kind)
        for step, batch in enumerate(batches([len(s) for s, _ in seqs], rows=rows)):
            hidden = reader.forward([seqs[i] for i in batch], kind)
            if step % 100 == 0:
                print(kind, step, flush=True)
            yield batch, [seqs[i][1] for i in batch], hidden

    last = {k: np.zeros((n, L, width), np.float16) for k in ("mean", "last", *QUESTIONS)}
    yes, few = np.zeros(n), np.zeros((n, len(neurons)), np.float32)
    windows, neuron_windows = [None] * n, [None] * n
    reader.watch(LAYERS, neurons)
    for batch, lengths, _ in passes("plain", 32):
        last["mean"][batch] = half(torch.stack([(reader.seen[l].float() * reader.share).sum(1) for l in LAYERS], 1))
        last["last"][batch] = half(torch.stack([reader.seen[l][:, -1] for l in LAYERS], 1))
        shared = reader.seen[WINDOW_LAYER]
        values = torch.zeros(*shared.shape[:2], len(neurons), device=shared.device)
        for key, v in reader.seen.items():
            if isinstance(key, tuple):
                values[:, :, torch.as_tensor(key[1], device=v.device)] = v
        few[batch] = (values * reader.share).sum(1).cpu().numpy()
        end = shared.shape[1] - len(reader.post["plain"])
        for r, (i, length) in enumerate(zip(batch, lengths)):
            windows[i] = half(window_means(shared[r, end - length:end]))
            neuron_windows[i] = half(window_means(values[r, end - length:end]))
    reader.watch(LAYERS)
    answers = torch.tensor([reader.tok(w, add_special_tokens=False).input_ids[0] for w in ("Yes", "No")], device=reader.device)
    head = reader.model.lm_head.weight[answers].detach().float()
    for kind in QUESTIONS:
        for batch, _, hidden in passes(kind, 32):
            last[kind][batch] = half(torch.stack([reader.seen[l][:, -1] for l in LAYERS], 1))
            if kind == "ask":
                logits = hidden.float() @ head.T
                yes[batch] = (logits[:, 0] - logits[:, 1]).cpu().numpy()
    for name, x in {**last, "yes": yes, "neurons": few, "windows": np.concatenate(windows), "neuron_windows": np.concatenate(neuron_windows),
                    "offsets": np.cumsum([0, *map(len, windows)])}.items():
        np.save(out / f"{name}.npy", x)
        print("saved", name, x.shape, flush=True)
    (out / "ids.json").write_text(json.dumps(df.id.tolist()))  # last, so its presence means the folder is complete


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--neurons", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--pick", type=Path)
    p.add_argument("--frozen", type=Path, help="json of neurons to add to the picked ones")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.out and (a.out / "ids.json").exists():
        return print("already done", a.out)
    with runlog("v2_pick" if a.pick else "v2_extract", prompts=str(a.prompts)) as info:
        df = pd.read_parquet(a.prompts, columns=["id", "text"])
        if a.pick:
            labels = pd.read_parquet(a.pick).set_index("id").label
            df["label"] = df.id.map(labels)
            df = df[df.label.isin(["attack", "ok"])].reset_index(drop=True)
        df = df.head(a.limit) if a.limit else df
        reader = Reader(a.model, REVISION if a.model == MODEL else None, a.device)
        if a.pick:
            frozen = [tuple(x) for x in json.loads(a.frozen.read_text())]
            chosen = [tuple(map(int, x)) for x in pick(reader, df)]
            a.neurons.write_text(json.dumps(frozen + [x for x in chosen if x not in set(frozen)]))  # the frozen 32 come first
        else:
            extract(reader, df, np.array(json.loads(a.neurons.read_text())), a.out)
        info["count"] = len(df)


if __name__ == "__main__":
    main()
