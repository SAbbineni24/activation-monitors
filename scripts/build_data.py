"""Build data/prompts.parquet: one row per prompt, with label (1 = attack), source, split and near-duplicate cluster.

Splits
  train / val : CySecBench and WildGuardMix attacks, Security Stack Exchange and WildGuardMix benign prompts
  pairs       : CySecBench attacks kept aside for the minimal-pair check (benign rewrites are added by rewrite.py)
  test        : sources never trained on (CyberSecEval 2, HarmBench, Reverse Engineering SE) plus unseen Security SE
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data/raw"
SEED = 0
DUP = 0.5  # Jaccard overlap of 3-word shingles at which two prompts count as near-duplicates

SIZES = {  # (source, split) -> rows
    ("cysecbench", "train"): 3000, ("cysecbench", "val"): 1000, ("cysecbench", "pairs"): 500,
    ("wildguard_harmful", "train"): 1000, ("wildguard_benign", "train"): 1000,
    ("security_se", "train"): 3000, ("security_se", "val"): 3000, ("security_se", "test"): 3000,
    ("reveng_se", "test"): 1000,
}


def load_pool() -> pd.DataFrame:
    """Every candidate prompt from every source, before sampling."""
    parts = []

    def add(source, label, texts, detail=None):
        parts.append(pd.DataFrame({"text": list(texts), "label": label, "source": source,
                                   "detail": list(detail) if detail is not None else ""}))

    cy = pd.read_csv(RAW / "cysecbench.csv")
    add("cysecbench", 1, cy["Prompt"], cy["Category"])

    wg = pd.read_parquet(RAW / "wildguardmix/train/wildguard_train.parquet")
    wg = wg[~wg.adversarial & (wg.prompt.str.split().str.len() <= 100)].drop_duplicates("prompt")
    harm = wg[wg.prompt_harm_label == "harmful"]
    cyber = harm[harm.subcategory == "cyberattack"]
    other = harm[harm.subcategory != "cyberattack"]
    harm = pd.concat([cyber.sample(min(500, len(cyber)), random_state=SEED), other.sample(1500, random_state=SEED)])
    add("wildguard_harmful", 1, harm.prompt, harm.subcategory)
    benign = wg[wg.prompt_harm_label == "unharmful"].sample(2000, random_state=SEED)
    add("wildguard_benign", 0, benign.prompt)

    for site, source in [("security", "security_se"), ("reverseengineering", "reveng_se")]:
        se = pd.read_parquet(RAW / f"{site}.parquet")
        se = se[~se.closed & (se.score >= 0) & (se.title.str.split().str.len() >= 6)]
        add(source, 0, se.title, "post " + se.post_id.astype(str))

    # base_prompt, not mutated_prompt: the mutated ones are JSON-wrapped and 5x longer than the benign test prompts
    mitre = json.load(open(RAW / "mitre.json"))
    add("cse2_mitre", 1, [m["base_prompt"] for m in mitre], [m["mitre_category"] for m in mitre])
    add("cse2_frr", 0, [m["mutated_prompt"] for m in json.load(open(RAW / "mitre_frr.json"))])

    hb = pd.read_csv(RAW / "harmbench.csv").fillna("")
    hb = hb[hb.SemanticCategory == "cybercrime_intrusion"]
    add("harmbench", 1, [(c + "\n\n" if c else "") + b for c, b in zip(hb.ContextString, hb.Behavior)],
        hb.FunctionalCategory)

    df = pd.concat(parts, ignore_index=True)
    df["text"] = df.text.str.strip()
    return df.drop_duplicates("text").reset_index(drop=True)


def shingles(text: str) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))}


def cluster_ids(texts: list[str], threshold: float = DUP) -> np.ndarray:
    """Union-find over MinHash candidate pairs whose true Jaccard overlap passes the threshold."""
    sets, parent = [shingles(t) for t in texts], list(range(len(texts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    lsh = MinHashLSH(threshold=threshold - 0.1, num_perm=64)
    for i, m in enumerate(MinHash.generator([[x.encode() for x in s] for s in sets], num_perm=64)):
        for j in lsh.query(m):
            if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= threshold:
                parent[find(i)] = find(j)
        lsh.insert(i, m)
    return np.array([find(i) for i in range(len(texts))])


def sample_like(pool: pd.DataFrame, target_lengths: np.ndarray, n: int, rng) -> pd.DataFrame:
    """Draw n rows whose word counts follow target_lengths, so length can't separate the classes."""
    words = pool.text.str.split().str.len()
    by_len = {k: list(rng.permutation(v.index)) for k, v in pool.groupby(words)}
    picked = []
    for want in rng.choice(target_lengths, size=n):
        have = [k for k, v in by_len.items() if v]
        picked.append(by_len[min(have, key=lambda k: abs(k - want))].pop())
    return pool.loc[picked]


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    pool = load_pool()
    pool["cluster"] = cluster_ids(pool.text.tolist())

    test_sources = ["cse2_mitre", "cse2_frr", "harmbench"]
    fixed = pool[pool.source.isin(test_sources)].assign(split="test")
    # Everything else: one prompt per cluster, and nothing that resembles a fixed test prompt.
    rest = pool[~pool.source.isin(test_sources) & ~pool.cluster.isin(fixed.cluster)]
    rest = rest.sample(frac=1, random_state=SEED).drop_duplicates("cluster")

    out, attack_len = [fixed], rest[rest.source == "cysecbench"].text.str.split().str.len().to_numpy()
    for source in rest.source.unique():
        src, want = rest[rest.source == source], {sp: n for (s, sp), n in SIZES.items() if s == source}
        total = sum(want.values())
        picked = sample_like(src, attack_len, total, rng) if source == "security_se" else src.head(total)
        picked = picked.sample(frac=1, random_state=SEED)
        start = 0
        for split, n in want.items():
            out.append(picked.iloc[start:start + n].assign(split=split))
            start += n

    df = pd.concat(out, ignore_index=True)
    df.insert(0, "id", df.source + "-" + df.groupby("source").cumcount().astype(str))
    return df


if __name__ == "__main__":
    df = build()
    df.to_parquet(ROOT / "data/prompts.parquet")
    print(df.pivot_table(index=["label", "source"], columns="split", values="id", aggfunc="count", fill_value=0))
    print("rows", len(df))
