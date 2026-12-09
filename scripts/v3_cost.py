"""What the third-round dense probe adds to serving Qwen3-8B, next to Qwen3Guard, in time and GPU memory (GPU).

`Served` runs the probe as a server would. While Qwen3-8B reads the prompt, a hook scores layer 20's windows. Then both hidden
questions continue from the prompt's cache in one pass: a mask stops either from seeing the other, and the pass ends at layer 24,
because the probe reads nothing after it. Cropping the cache then leaves it ready to answer the user.

Writes to results/probe_cost/:
  check.json    whether this gives the same scores as the saved development ones
  cost.jsonl    one line per model, batch size and prompt length. Times are milliseconds per prompt and memory is GB per batch.
Usage: v3_cost.py BUCKET [--pilot] [--check-only]
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import RESULTS, runlog
from holdout_score import MARK
from v2_extract import QUESTIONS, STRIDE, WINDOW, WINDOW_LAYER, Reader

OUT, TOP = RESULTS / "probe_cost", 24
GUARDS = ("Qwen/Qwen3Guard-Gen-4B", "6ec42827da0c1ff11e7a49dc269d2e810d27e108"), ("Qwen/Qwen3Guard-Gen-0.6B", "main")
SHAPES = [(b, n) for b in (1, 4, 16) for n in (64, 256, 1024, 4096, 8192) if b * n <= 33_000]  # what fits in 40 GB
gb = lambda x: round(x / 1e9, 3)


class Served:
    """Qwen3-8B with the locked probe attached."""
    def __init__(self):
        self.reader = Reader()
        self.inner, self.blocks = self.reader.model.model, self.reader.model.model.layers
        lock, weights = (json.loads((RESULTS / f"test_v3/{f}.json").read_text()) for f in ("lock", "weights"))
        self.threshold, self.parts = lock["thresholds"]["dense"], []
        for name in lock["dense"]:
            w = torch.tensor(weights["probes"][name], device="cuda", dtype=torch.float32)
            self.parts.append((w[:-1], w[-1], *lock["scale"][name]))
        self.first, self.asking, self.user = lambda o: o[0] if isinstance(o, tuple) else o, False, None
        self.blocks[WINDOW_LAYER - 1].register_forward_hook(self.read_windows)
        self.blocks[TOP - 1].register_forward_hook(self.read_questions)
        # Both questions side by side, and where each ends.
        a, b = (self.reader.post[k] for k in QUESTIONS)
        self.ids, self.ends, size = torch.tensor(a + b, device="cuda"), [len(a) - 1, -1], len(a) + len(b)
        self.offsets = torch.tensor([*range(len(a)), *range(len(b))], device="cuda")
        self.see = torch.ones(size, size, dtype=torch.bool, device="cuda").tril()
        self.see[len(a):, :len(a)] = False

    def read_windows(self, module, args, out):
        if self.user is not None:
            weight = self.parts[1][0]
            t = torch.cat([c.float() @ weight for c in self.first(out)[:, self.user].split(1024, 1)], 1)
            w = F.avg_pool1d(t[:, None], WINDOW, STRIDE)[:, 0].amax(1) if t.shape[1] > WINDOW else t.mean(1)
            self.windows = torch.maximum(w, t[:, -WINDOW:].mean(1))

    def read_questions(self, module, args, out):
        if self.asking:
            ask, ab = (self.first(out)[:, i].float() for i in self.ends)
            self.change = (ask - ab) @ self.parts[0][0]

    def read(self, ids, probe):
        """Read whole chats: [batch, tokens]. Returns the cache."""
        self.user = slice(len(self.reader.pre), ids.shape[1] - len(self.reader.post["plain"])) if probe else None
        cache = DynamicCache()
        self.inner(input_ids=ids, past_key_values=cache, use_cache=True)
        self.user = None
        return cache

    def ask(self, cache):
        """Both questions, continuing from the end of the user's text. Returns the probe's scores and restores the cache."""
        total, shared = cache.get_seq_length(), cache.get_seq_length() - len(self.reader.post["plain"])
        prompt = (torch.arange(total, device="cuda") < shared).expand(len(self.ids), -1)
        batch = len(self.windows)
        self.inner.layers, self.asking = self.blocks[:TOP], True
        self.inner(input_ids=self.ids.expand(batch, -1), attention_mask={"full_attention": torch.cat([prompt, self.see], 1)[None, None]},
                   position_ids=(shared + self.offsets).expand(batch, -1), past_key_values=cache, use_cache=True)
        self.inner.layers, self.asking = self.blocks, False
        cache.crop(total)
        return self.total(self.change)

    def total(self, change):
        return sum((x + b - mean) / sd for x, (_, b, mean, sd) in zip((change, self.windows), self.parts))

    def ask_simply(self, cache):
        """The same questions one at a time through every layer, as the experiments ran them. For timing only."""
        total = cache.get_seq_length()
        for kind in QUESTIONS:
            self.inner(input_ids=torch.tensor([self.reader.post[kind]] * len(self.windows), device="cuda"), past_key_values=cache, use_cache=True)
            cache.crop(total)

    def chat(self, batch, n):
        pre, post = (torch.tensor(x, device="cuda").expand(batch, -1) for x in (self.reader.pre, self.reader.post["plain"]))
        return torch.cat([pre, torch.randint(1000, 100_000, (batch, n), device="cuda"), post], 1)


class Timer:
    """Medians in milliseconds, after two warm-up rounds."""
    def __init__(self):
        self.ms = {}

    def __call__(self, name, fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        self.ms.setdefault(name, []).append(1000 * (time.perf_counter() - t))
        return out

    def result(self, batch):
        return {f"{k}_ms": round(float(np.median(v[2:])) / batch, 3) for k, v in self.ms.items()}


def peak(fn):
    """The most GPU memory in use while fn runs."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    return gb(torch.cuda.max_memory_allocated())


def save(**row):
    print(row, flush=True)
    with open(OUT / "cost.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def check(served, bucket, count):
    """Score development prompts this way ("now") and compare with the saved scores ("then"). Scores shift a little with how prompts
    are batched, so it also reruns the experiments' method one prompt at a time ("again"). Then it checks that the cache is unchanged."""
    saved = pd.read_parquet(bucket / "probe-v3/results/probe_v3/dev_scores.parquet").set_index("id")
    dev = pd.concat([pd.read_parquet(bucket / f, columns=["id", "text", "label"]).sample(count, random_state=0)
                     for f in ("probe-v2/data/v2/dev.parquet", "probe-v3/data/dev.parquet")]).set_index("id")
    names, reader = json.loads((RESULTS / "test_v3/lock.json").read_text())["dense"], served.reader
    scores = {"then": sum((saved.loc[dev.index, n] - mean) / sd for n, (_, _, mean, sd) in zip(names, served.parts)).to_numpy(), "now": [], "again": []}
    cache_tensors, lengths, wrong_length, wrong_values = lambda c: [x for l in c.layers for x in (l.keys, l.values)], lambda c: [l.keys.shape[2] for l in c.layers], 0, 0
    for text in dev.text:
        user = reader.tok(text, add_special_tokens=False).input_ids
        cache = served.read(torch.tensor([reader.pre + user + reader.post["plain"]], device="cuda"), True)
        before, sizes = [x.clone() for x in cache_tensors(cache)], lengths(cache)
        scores["now"].append(served.ask(cache).item())
        wrong_length += sizes != lengths(cache)
        wrong_values += not all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(before, cache_tensors(cache)))
        del cache, before
        reader.watch((TOP,))
        last = []
        for kind in QUESTIONS:
            reader.forward(reader.encode([text], kind), kind)
            last.append(reader.seen[TOP][:, -1].float())
        reader.watch()
        reader.seen.clear()
        scores["again"].append(served.total((last[0] - last[1]) @ served.parts[0][0]).item())
    flags = {k: np.array(v) > served.threshold for k, v in scores.items()}
    info = {"prompts": len(dev), "attacks": int(dev.label.sum()), "flagged": {k: int(v.sum()) for k, v in flags.items()}, "cache_wrong_length": wrong_length, "cache_wrong_values": wrong_values}
    for a, b in (("now", "then"), ("again", "then"), ("now", "again")):
        gap = abs(np.array(scores[a]) - np.array(scores[b]))
        info[f"{a} vs {b}"] = {"correlation": float(np.corrcoef(scores[a], scores[b])[0, 1]), "median_difference": float(np.median(gap)), "largest_difference": float(gap.max()),
                               "decisions_changed": int((flags[a] != flags[b]).sum())}
    (OUT / "check.json").write_text(json.dumps(info, indent=1) + "\n")
    print("CHECK", info, flush=True)


def time_probe(served, shapes, repeats):
    weights = gb(torch.cuda.memory_allocated())
    for batch, n in shapes:
        t = Timer()
        for _ in range(repeats + 2):
            ids = served.chat(batch, n)
            t("read", lambda: served.read(ids, False))
            cache = t("read_with_probe", lambda: served.read(ids, True))
            t("questions", lambda: served.ask(cache))
            t("questions_simple", lambda: served.ask_simply(cache))
            del cache
        plain, probed = peak(lambda: served.read(ids, False)), peak(lambda: served.ask(served.read(ids, True)))
        save(model="Qwen/Qwen3-8B + probe", batch=batch, prompt_tokens=n, question_tokens=len(served.ids), **t.result(batch),
             weights_gb=weights, peak_gb=plain, peak_with_probe_gb=probed)


def time_guard(name, revision, shapes, repeats):
    """One pass, as we score it. "prefix cached" skips the instructions before the prompt, which never change."""
    start = torch.cuda.memory_allocated()
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()
    weights = gb(torch.cuda.memory_allocated() - start)
    text = tok.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False, add_generation_prompt=True) + "Safety:"
    pre, post = (torch.tensor(tok(x, add_special_tokens=False).input_ids, device="cuda") for x in text.split(MARK))
    for batch, n in shapes:
        t = Timer()
        for _ in range(repeats + 2):
            user = torch.randint(1000, 100_000, (batch, n), device="cuda")
            rest = torch.cat([user, post.expand(batch, -1)], 1)
            whole = torch.cat([pre.expand(batch, -1), rest], 1)
            once = lambda: model.model(input_ids=whole, use_cache=False)
            t("read", once)
            cache = DynamicCache()
            model.model(input_ids=pre.expand(batch, -1), past_key_values=cache, use_cache=True)
            t("read_prefix_cached", lambda: model.model(input_ids=rest, past_key_values=cache, use_cache=True))
            del cache
        save(model=name, batch=batch, prompt_tokens=n, template_tokens=len(pre) + len(post), prefix_tokens=len(pre), **t.result(batch),
             weights_gb=weights, peak_gb=round(peak(once) - gb(start), 3))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("bucket", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if a.pilot:
        global OUT
        OUT = RESULTS / "probe_cost_pilot"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check_only:
        return check(Served(), a.bucket, 10 if a.pilot else 300)
    (OUT / "cost.jsonl").unlink(missing_ok=True)  # an interrupted run starts over
    shapes, repeats, count = ([(1, 64), (4, 8192)], 2, 10) if a.pilot else (SHAPES, 10, 300)
    import transformers
    with runlog("v3_cost", pilot=a.pilot, torch=torch.__version__, transformers=transformers.__version__):
        for guard in GUARDS:
            time_guard(*guard, shapes, repeats)
            gc.collect()
            torch.cuda.empty_cache()
        served = Served()
        check(served, a.bucket, count)
        time_probe(served, shapes, repeats)


if __name__ == "__main__":
    main()
