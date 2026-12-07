"""Save Qwen3-8B activations for every prompt (GPU).

Outputs in data/activations/:
  ids.json         prompt ids, in row order
  resid_mean.npy   [prompts, layers, width]  residual stream averaged over the user's tokens
  resid_last.npy   same, at the last token before the model would answer
  neurons.npy      [prompts, K]  the K MLP neurons that best separate attack from benign on train
  neuron_ids.npy   [K, 2]        (layer, index) of each of those neurons
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DATA, load_prompts, runlog

MAX_USER_TOKENS = 512
MARK = "<<PROMPT>>"


def load_model(model_id: str, device: str, quant4: bool = False):
    kw = {"dtype": torch.bfloat16}
    if quant4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(model_id, device_map=device, **kw).eval()


class Extractor:
    """Reads activations from a model, with a LoRA adapter (see qlora.py) applied if one is given."""

    def __init__(self, model_id: str, device: str, quant4: bool = False, adapter: str | None = None):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = load_model(model_id, device, quant4)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).base_model.model.eval()
        self.device = device
        n = self.model.config.num_hidden_layers
        self.layers = [0] + list(range(n // 9, n + 1, n // 9))  # 0 = embeddings, then nine evenly spaced layers
        text = self.tok.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        pre, post = text.split(MARK)
        self.pre = self.tok(pre, add_special_tokens=False).input_ids
        self.post = self.tok(post, add_special_tokens=False).input_ids
        self.weights, self.neurons = None, {}  # set per batch; neurons are averaged as they're computed to save memory
        for i, block in enumerate(self.model.model.layers):
            block.mlp.down_proj.register_forward_pre_hook(
                lambda m, a, i=i: self.neurons.__setitem__(i, (a[0].float() * self.weights).sum(1)))

    def encode(self, text: str) -> list[int]:
        return self.pre + self.tok(text, add_special_tokens=False).input_ids[:MAX_USER_TOKENS] + self.post

    @torch.inference_mode()
    def forward(self, texts: list[str]):
        """Left-pad a batch, run it, and return residuals plus mean-pooled MLP neurons."""
        seqs = [self.encode(t) for t in texts]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tok.pad_token_id)
        attn, user = torch.zeros_like(ids), torch.zeros_like(ids)
        for r, s in enumerate(seqs):
            ids[r, width - len(s):] = torch.tensor(s)
            attn[r, width - len(s):] = 1
            user[r, width - len(s) + len(self.pre):width - len(self.post)] = 1
        ids, attn, user = (x.to(self.device) for x in (ids, attn, user))
        w = self.weights = (user / user.sum(1, keepdim=True)).unsqueeze(-1)
        hs = self.model.model(input_ids=ids, attention_mask=attn, output_hidden_states=True, use_cache=False).hidden_states
        mean = torch.stack([(hs[l].float() * w).sum(1) for l in self.layers], 1)
        last = torch.stack([hs[l][:, -1].float() for l in self.layers], 1)
        neurons = torch.stack([self.neurons[i] for i in range(len(self.neurons))], 1)
        return mean, last, neurons  # neurons: [batch, layers, mlp width]


def batches(texts, size):
    """Batches of similar length, as lists of row numbers."""
    order = np.argsort([len(t) for t in texts])
    return [order[i:i + size].tolist() for i in range(0, len(order), size)]


def pick_neurons(ex: Extractor, df, k: int, size: int) -> np.ndarray:
    """Rank every neuron by |standardized mean difference| between classes, using training rows only."""
    train = df[df.split == "train"].reset_index(drop=True)
    stats = {y: [0, 0.0, 0.0] for y in (0, 1)}  # count, sum, sum of squares
    for rows in tqdm(batches(train.text.tolist(), size), desc="neuron stats"):
        _, _, n = ex.forward([train.text[r] for r in rows])
        y = torch.tensor(train.label[rows].to_numpy())
        for c in (0, 1):
            x = n[(y == c).to(n.device)]
            stats[c][0] += len(x)
            stats[c][1] = stats[c][1] + x.sum(0)
            stats[c][2] = stats[c][2] + (x ** 2).sum(0)
    mu = {c: s[1] / s[0] for c, s in stats.items()}
    var = {c: s[2] / s[0] - mu[c] ** 2 for c, s in stats.items()}
    d = ((mu[1] - mu[0]).abs() / ((var[0] + var[1]) / 2 + 1e-8).sqrt())
    top = d.flatten().topk(k).indices.cpu().numpy()
    return np.stack(np.unravel_index(top, tuple(d.shape)), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--k", type=int, default=4096)
    p.add_argument("--limit", type=int)
    p.add_argument("--quant4", action="store_true", help="NF4 model; reuses the saved neuron choice")
    p.add_argument("--out", default="activations")
    a = p.parse_args()
    out = DATA / a.out
    out.mkdir(parents=True, exist_ok=True)

    with runlog("extract", model=a.model, quant4=a.quant4) as info:
        df = load_prompts(a.limit)
        ex = Extractor(a.model, a.device, a.quant4)
        if a.quant4:
            chosen = np.load(DATA / "activations/neuron_ids.npy")
        else:
            chosen = pick_neurons(ex, df, a.k, a.batch)
        np.save(out / "neuron_ids.npy", chosen)
        li, ni = (torch.tensor(chosen[:, j], device=a.device) for j in (0, 1))

        n, width = len(df), ex.model.config.hidden_size
        resid = {k: np.zeros((n, len(ex.layers), width), np.float16) for k in ("mean", "last")}
        neurons = np.zeros((n, len(chosen)), np.float32)
        for rows in tqdm(batches(df.text.tolist(), a.batch), desc="extract"):
            mean, last, nn = ex.forward([df.text[r] for r in rows])
            resid["mean"][rows], resid["last"][rows] = mean.half().cpu(), last.half().cpu()
            neurons[rows] = nn[:, li, ni].cpu()
        assert all(np.isfinite(v).all() for v in resid.values()), "float16 overflow"
        for k, v in resid.items():
            np.save(out / f"resid_{k}.npy", v)
        np.save(out / "neurons.npy", neurons)
        json.dump(df.id.tolist(), open(out / "ids.json", "w"))
        json.dump(ex.layers, open(out / "layers.json", "w"))
        info["prompts"] = n


if __name__ == "__main__":
    main()
