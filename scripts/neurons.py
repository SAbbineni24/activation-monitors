"""Find out what the probe's 32 neurons respond to, describe each one, and test the descriptions (GPU).

  --step find      run Qwen3-8B over web text (FineWeb-Edu) and keep the text that activates each neuron most, or with
                   --text prompts, over our training prompts, as the probe reads them
  --step describe  gpt-oss-20b describes each neuron from that text, then uses the description to guess how strongly the
                   neuron responds to 20 unseen snippets. A description's score is the correlation between guess and truth.

A description "beats chance" if it scores above the 95th percentile of the other 31 neurons' descriptions on the same
snippets. Half of the documents are used to write descriptions and the other half to test them.
Writes results/neuron_text.json and results/neurons.json, or neuron_text_prompts.json and neurons_prompts.json.
"""
import argparse
import json
import re

import numpy as np

from common import DATA, RESULTS, load_prompts, runlog

CHUNK, SKIP, WINDOW = 128, 8, 12  # tokens per chunk; leading tokens ignored (no context yet); tokens shown each side of a peak
PER_DOC, N_SHOW, N_TEST = 2, 15, 10
EXPLAINER = "openai/gpt-oss-20b"

DESCRIBE = """Below are pieces of text that strongly activate one neuron in a language model. The words it responds to \
most are inside <<double brackets>>.

{examples}

What does this neuron respond to? Look for what the bracketed words and their context share. Reply with one specific \
phrase of at most 15 words, such as "words about breaking into computer systems" or "the end of a quoted sentence"."""

GUESS = """A neuron in a language model responds to: {description}

How strongly would it respond to each piece of text below? Use 0 for not at all and 10 for as strongly as possible.

{snippets}

Reply with {n} whole numbers separated by commas, one for each text in order, and nothing else."""


def chunks(tok, n_tokens: int):
    """Token chunks from FineWeb-Edu as (document number, ids), at most PER_DOC from each document."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    path = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"
    doc, count = 0, 0
    for batch in pq.ParquetFile(HfFileSystem().open(path)).iter_batches(1000, columns=["text"]):
        for ids in tok([t.as_py()[:4000] for t in batch["text"]], add_special_tokens=False).input_ids:
            for i in range(0, min(len(ids), PER_DOC * CHUNK) - CHUNK + 1, CHUNK):
                yield doc, ids[i:i + CHUNK]
                count += CHUNK
            doc += 1
        if count >= n_tokens:
            return


def save_text(neurons, weights, strength, groups, snippet, path):
    """For each neuron, save snippets from the strongest texts plus a held-out test set.

    strength is [texts, neurons, 2]: how strongly each text drives each neuron up, and down. A neuron can swing both ways,
    so we describe the direction with the stronger peaks. Texts in the same group (a document, or near-duplicate prompts)
    stay on one side of the write/test split, and only the strongest of them is used.
    """
    rng, half, out = np.random.default_rng(0), groups % 2 == 0, []
    write, test = np.flatnonzero(half), np.flatnonzero(~half)
    for n, (layer, index) in enumerate(neurons.tolist()):
        side = int(np.argmax([np.sort(strength[write, n, s])[-N_SHOW:].mean() for s in (0, 1)]))

        def top(rows, k):
            rows = rows[np.argsort(-strength[rows, n, side])]
            return rows[np.sort(np.unique(groups[rows], return_index=True)[1])][:k]

        held_out = np.r_[top(test, N_TEST), rng.choice(test, N_TEST, replace=False)]
        out.append({"layer": layer, "index": index, "fires": "low" if side else "high", "weight": float(weights[n]),
                    # Does firing push the probe toward "attack" or "benign"?
                    "pushes": "attack" if (weights[n] > 0) == (side == 0) else "benign",
                    "examples": [snippet(c, n, side) for c in top(write, N_SHOW)],
                    "test": [snippet(c, n, side) for c in rng.permutation(held_out)]})
    json.dump(out, open(path, "w"), indent=1)


def bracket(tokens: list[str], a: np.ndarray, peak: float) -> str:
    """Join tokens, with the ones that reach half of the peak in double brackets."""
    return "".join(f"<<{t}>>" if x >= peak / 2 > 0 else t for t, x in zip(tokens, a)).replace(">><<", "").replace("\n", " ")


def find(n_tokens: int, batch: int, prompts: bool):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from extract import MARK
    name = "Qwen/Qwen3-8B"
    probes = np.load(RESULTS / "probes.npz")
    neurons = np.load(DATA / "activations/neuron_ids.npy")[probes["neuron_columns"]]
    weights = probes["neurons"][:-1]

    with runlog("neurons_find", model=name) as info:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        seen = {}
        for layer in set(neurons[:, 0].tolist()):
            model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda m, a, l=layer: seen.__setitem__(l, a[0]))

        @torch.inference_mode()
        def activations(ids):  # [chunks, tokens, 32]
            model.model(input_ids=torch.tensor(ids, device="cuda"), use_cache=False)
            return torch.stack([seen[l][..., i] for l, i in neurons.tolist()], -1).float()

        if prompts:
            # Rank whole prompts by the neuron's average over them, which is what the probe reads.
            df = load_prompts()
            df = df[(df.split == "train") & (df.text.str.split().str.len() >= 5)].reset_index(drop=True)
            pre, post = (tok(t, add_special_tokens=False).input_ids for t in tok.apply_chat_template(
                [{"role": "user", "content": MARK}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split(MARK))
            ids = [tok(t, add_special_tokens=False).input_ids for t in df.text]
            acts = [activations([pre + x + post])[0, len(pre):len(pre) + len(x)].cpu().numpy() for x in tqdm(ids, mininterval=30)]
            mean = np.array([a.mean(0) for a in acts])

            def whole(i: int, n: int, side: int) -> dict:
                a = acts[i][:, n] * (-1 if side else 1)
                return {"text": bracket([tok.decode([t]) for t in ids[i]], a, a.max()), "plain": df.text[i].replace("\n", " "), "value": float(a.mean())}

            info["prompts"] = len(df)
            save_text(neurons, weights, np.stack([mean, -mean], -1), df.cluster.to_numpy(), whole, RESULTS / "neuron_text_prompts.json")
            return

        docs, tokens = zip(*chunks(tok, n_tokens))
        docs, tokens = np.array(docs), np.array(tokens, np.int32)
        peak = np.empty((len(tokens), len(neurons), 2), np.float32)  # each chunk's highest and lowest value per neuron
        where = np.empty_like(peak, np.int16)
        for i in tqdm(range(0, len(tokens), batch), mininterval=30):
            a = activations(tokens[i:i + batch])[:, SKIP:]
            for side, (v, p) in enumerate([a.max(1), (-a).max(1)]):
                peak[i:i + batch, :, side], where[i:i + batch, :, side] = v.cpu(), p.cpu() + SKIP
        info["tokens"] = int(tokens.size)

        def around_peak(chunk: int, n: int, side: int) -> dict:
            a = activations(tokens[chunk:chunk + 1])[0, :, n].cpu().numpy() * (-1 if side else 1)
            mid = int(where[chunk, n, side])
            span = slice(max(SKIP, mid - WINDOW), min(CHUNK, mid + WINDOW + 1))
            part = tokens[chunk, span].tolist()
            return {"text": bracket([tok.decode([t]) for t in part], a[span], peak[chunk, n, side]), "plain": tok.decode(part).replace("\n", " "),
                    "value": float(peak[chunk, n, side])}

        save_text(neurons, weights, peak, docs, around_peak, RESULTS / "neuron_text.json")


def final(raw: str) -> str:
    """gpt-oss answers in channels; keep only the final one."""
    m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\||$)", raw, re.S)
    return m.group(1).strip().strip('"') if m else ""


def correlation(reply: str, truth: list[float]) -> float:
    """How well the guessed numbers track the neuron's real values; 0 if the reply is unreadable or all the same."""
    guess = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", reply)]
    return float(np.corrcoef(guess, truth)[0, 1]) if len(guess) == len(truth) and len(set(guess)) > 1 else 0.0


def describe(suffix: str):
    from vllm import LLM, SamplingParams
    from rewrite import REFUSAL
    with runlog("neurons_describe", model=EXPLAINER) as info:
        neurons = json.load(open(RESULTS / f"neuron_text{suffix}.json"))
        llm = LLM(model=EXPLAINER, max_model_len=8192, gpu_memory_utilization=0.9)

        def ask(prompts):
            """One answer per prompt. gpt-oss sometimes thinks until it runs out of tokens, or refuses; those are asked again."""
            answers = [""] * len(prompts)
            for seed in range(6):
                todo = [i for i, x in enumerate(answers) if not x or REFUSAL.match(x)]
                params = SamplingParams(temperature=0.7 if seed else 0, seed=seed, max_tokens=4096, skip_special_tokens=False)
                outs = llm.chat([[{"role": "user", "content": prompts[i]}] for i in todo], params, chat_template_kwargs={"reasoning_effort": "low"}) if todo else []
                for i, o in zip(todo, outs):
                    answers[i] = final(o.outputs[0].text)
            return ["" if REFUSAL.match(x) else x for x in answers]

        descriptions = ask([DESCRIBE.format(examples="\n".join(f"{i}. {e['text']}" for i, e in enumerate(n["examples"], 1))) for n in neurons])
        info["blank"] = descriptions.count("")
        guesses = ask([GUESS.format(description=d, n=len(n["test"]), snippets="\n".join(f"{i}. {t['plain']}" for i, t in enumerate(n["test"], 1)))
                       for n in neurons for d in descriptions])
        size = len(neurons)
        score = np.array([correlation(g, [t["value"] for t in neurons[i // size]["test"]]) for i, g in enumerate(guesses)]).reshape(size, size)
        for i, n in enumerate(neurons):
            others = np.delete(score[i], i)
            n |= {"description": descriptions[i], "score": score[i, i], "chance_95": float(np.quantile(others, 0.95))}
            n["beats_chance"] = bool(n["score"] > n["chance_95"])
            n["examples"], _ = n["examples"][:5], n.pop("test")
        info["beat_chance"] = float(np.mean([n["beats_chance"] for n in neurons]))
        info["unreadable"] = int(sum(g.count(",") != 2 * N_TEST - 1 for g in guesses))
        json.dump(neurons, open(RESULTS / f"neurons{suffix}.json", "w"), indent=1)
        for n in neurons:
            print(f"{n['score']:.2f} vs {n['chance_95']:.2f}  {n['pushes']:6}  L{n['layer']} #{n['index']}  {n['description']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["find", "describe"], required=True)
    p.add_argument("--tokens", type=int, default=5_000_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--text", choices=["web", "prompts"], default="web")
    a = p.parse_args()
    find(a.tokens, a.batch, a.text == "prompts") if a.step == "find" else describe("_prompts" if a.text == "prompts" else "")
