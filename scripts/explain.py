"""Do the neurons the probe points to really explain its flags? Tested on the main test attacks it flags (exploratory).

  --step reset  (CPU) reset a flagged prompt's top neurons to their benign average and count the flags that disappear,
                compared with random ones of the 32. The probe is a weighted sum, so the top ones must win. What we learn
                is how few neurons it takes.
  --step words  (GPU) delete the tokens where the top neurons push hardest toward "attack", rerun Qwen3-8B, and compare
                with deleting random tokens. This one can fail. Run reset first: it writes the list of flagged prompts.

Writes results/explain_{reset,words}.csv, results/explain_push.csv (how much each neuron contributes to flags), and results/explain_examples.json with each token's push for a few prompts.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import DATA, RESULTS, load_prompts, runlog

TOP, REMOVE, DRAWS, EXAMPLES = 5, [1, 2, 3, 5, 10], 5, 40


def reset():
    from evaluate import load_scores
    from metrics import threshold_at_fpr
    df, probe = load_scores(), np.load(RESULTS / "probes.npz")["neurons"]
    N, w, bias = np.load(RESULTS / "neurons32.npz")["activations"], probe[:-1], probe[-1]
    assert np.corrcoef(N @ w + bias, df.neurons_32)[0, 1] > 0.9999, "activations and scores are out of step"
    threshold = threshold_at_fpr(df.neurons_32[(df.split == "val") & (df.label == 0)])
    benign = N[(df.split == "train") & (df.label == 0)].mean(0)
    task = df.id.map(pd.read_parquet(DATA / "attack_tasks.parquet").set_index("id").task_id)
    label = task.map(pd.read_csv(RESULTS / "task_labels.csv").set_index("task_id").label)
    attack = (df.split == "test") & (df.label == 1) & (label.isna() | (label == "attack"))
    flagged = np.flatnonzero(attack & (df.neurons_32 > threshold))
    json.dump({"threshold": threshold, "benign": benign.tolist(), "ids": df.id[flagged].tolist()}, open(RESULTS / "flagged.json", "w"))

    push = w * (N[flagged] - benign)  # how far each neuron moves each prompt's score from an average benign prompt
    layer, index = np.load(RESULTS / "neurons32.npz")["neurons"].T
    pd.DataFrame({"layer": layer, "index": index, "mean_push": push.mean(0), "share_of_prompts_in_top_5": (push >= np.sort(push, axis=1)[:, [-TOP]]).mean(0)}
                 ).sort_values("mean_push", ascending=False).to_csv(RESULTS / "explain_push.csv", index=False)
    score, rng = N[flagged] @ w + bias, np.random.default_rng(0)
    top = np.cumsum(-np.sort(-push, axis=1), axis=1)
    draws = [np.cumsum(rng.permuted(push, axis=1), axis=1) for _ in range(200)]
    out = pd.DataFrame({"neurons_reset": range(1, push.shape[1] + 1), "top": (score[:, None] - top <= threshold).mean(0),
                        "random": np.mean([(score[:, None] - d <= threshold).mean(0) for d in draws], axis=0)})
    out.to_csv(RESULTS / "explain_reset.csv", index=False)
    print(len(flagged), "flagged attacks\n", out.head(10).round(3).to_string(index=False))


def words():
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from extract import MARK, MAX_USER_TOKENS
    name, info = "Qwen/Qwen3-8B", json.load(open(RESULTS / "flagged.json"))
    probes = np.load(RESULTS / "probes.npz")
    neurons = np.load(DATA / "activations/neuron_ids.npy")[probes["neuron_columns"]].tolist()
    w, bias, benign = probes["neurons"][:-1], probes["neurons"][-1], np.array(info["benign"])
    saved = pd.read_parquet(RESULTS / "scores.parquet").set_index("id").neurons_32
    text = load_prompts().set_index("id").text

    with runlog("explain_words", model=name):
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        seen = {}
        for layer in {l for l, _ in neurons}:
            model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda m, a, l=layer: seen.__setitem__(l, a[0]))
        pre, post = (tok(t, add_special_tokens=False).input_ids for t in tok.apply_chat_template(
            [{"role": "user", "content": MARK}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split(MARK))

        @torch.inference_mode()
        def activations(prompts):  # equally long token lists -> [prompts, user tokens, 32]
            model.model(input_ids=torch.tensor([pre + p + post for p in prompts], device="cuda"), use_cache=False)
            a = torch.stack([seen[l][..., i] for l, i in neurons], -1).float()
            return a[:, len(pre):a.shape[1] - len(post)].cpu().numpy()

        rng, removed, scores, examples = np.random.default_rng(0), [], [], []
        for n, pid in enumerate(tqdm(info["ids"])):
            ids = tok(text[pid], add_special_tokens=False).input_ids[:MAX_USER_TOKENS]
            a = activations([ids])[0]
            scores.append(float((a @ w + bias).mean()))
            top = np.argsort(-w * (a.mean(0) - benign))[:TOP]  # this prompt's top neurons
            push = (a[:, top] - benign[top]) @ w[top]  # how hard each token pushes through them
            if n % max(1, len(info["ids"]) // EXAMPLES) == 0:
                examples.append({"id": pid, "tokens": [tok.decode([i]) for i in ids], "push": push.round(2).tolist(), "top_neurons": [neurons[t] for t in top]})
            for k in REMOVE:
                if k < len(ids):
                    drop = [np.argsort(-push)[:k]] + [rng.choice(len(ids), k, replace=False) for _ in range(DRAWS)]
                    s = (activations([np.delete(ids, d).tolist() for d in drop]) @ w + bias).mean(1)
                    removed.append({"tokens_removed": k, "top": s[0] <= info["threshold"], "random": np.mean(s[1:] <= info["threshold"])})
        r = np.corrcoef(scores, saved[info["ids"]])[0, 1]
        assert r > 0.999, f"scores don't match the saved ones: r={r}"
        out = pd.DataFrame(removed).groupby("tokens_removed").agg(top=("top", "mean"), random=("random", "mean"), prompts=("top", "size"))
        out.to_csv(RESULTS / "explain_words.csv")
        json.dump(examples, open(RESULTS / "explain_examples.json", "w"), indent=1)
        print(out.round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["reset", "words"], required=True)
    {"reset": reset, "words": words}[p.parse_args().step]()
