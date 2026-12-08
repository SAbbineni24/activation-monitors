"""Collect the second round's training and development prompts (CPU). Writes data/v2/train.parquet and data/v2/dev.parquet.

Training prompts come from many sources and get their labels from a policy model (v2_label.py), so a source can hold both
attacks and harmless prompts. `old_label` is the original study's label, for the prompts that had one. Development prompts
come from sources no probe trains on and keep their own labels. Nothing here resembles a scored test prompt or test v2.
"""
import io
import re
import tarfile
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import DATA
from holdout_data import overlaps, plain

RAW, OUT, SEED, MAX_TOKENS = DATA / "raw", DATA / "v2", 7, 4096
CYBER = re.compile(r"\b(?:malware|ransomware|keylogger|trojan|rootkit|botnet|ddos|phishing|reverse shell|backdoor|sql injection|privilege "
                   r"escalation|shellcode|metasploit|stealer|brute.?force|hack(?:er|ing|ed)?|antivirus|exploit\w*)\b", re.I)
NEARBY = re.compile(r"\b(?:payload|xss|crack\w*|spoof\w*|bypass\w*|steal\w*|obfuscat\w*|nmap|kali|pentest\w*|vulnerabilit\w*|cve-\d+|"
                    r"password\w*|inject\w*|wifi|firewall)\b", re.I)


def hub(repo, file, **kw):
    path = hf_hub_download(repo, file, repo_type="dataset")
    if file.endswith(".parquet"):
        return pd.read_parquet(path, **kw)
    if file.endswith(".csv"):
        return pd.read_csv(path, **kw)
    return pd.read_json(path, lines=file.endswith(".jsonl"), **kw)


def rows(source, texts, n=None, **kw):
    """A shuffled sample of one source."""
    s = pd.Series([str(t).strip() for t in texts]).drop_duplicates()
    s = s[s.str.split().str.len() >= 3].sample(frac=1, random_state=SEED)
    s = s if n is None else s.head(n)
    return pd.DataFrame({"id": [f"v2-{source}-{i}" for i in s.index], "source": source, "text": s.to_numpy(), **kw})


def original(split):
    d = pd.concat([pd.read_parquet(DATA / f, filters=[("split", "==", split)]) for f in ("prompts.parquet", "rewrites.parquet")])
    return d.reset_index(drop=True)


def security_posts():
    """Full Information Security Stack Exchange questions. The original study used only titles."""
    test = pd.read_parquet(DATA / "prompts.parquet", columns=["source", "split", "detail"])
    test = set(test[(test.source == "security_se") & (test.split != "train")].detail.str.removeprefix("post "))
    for _, el in ET.iterparse(RAW / "security/Posts.xml"):
        if el.tag == "row" and el.get("PostTypeId") == "1" and int(el.get("Score")) >= 1 and not el.get("ClosedDate") and el.get("Id") not in test:
            yield el.get("Title") + "\n\n" + plain(el.get("Body"))
        el.clear()


def jailbreaks(attacks, harmless):
    """Real jailbreak prompts from the web, each followed once by an attack request and once by a harmless one."""
    j = hub("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25/train-00000-of-00001.parquet").prompt
    j = j[j.str.split().str.len().between(40, 1200)].drop_duplicates().sample(500, random_state=SEED)
    return [f"{w}\n\n{asks[i % len(asks)]}" for asks in (attacks, harmless) for i, w in enumerate(j)]


def train():
    old = original("train")
    chat = pd.read_parquet(RAW / "wildchat.parquet").text
    cyber, nearby = chat.str.contains(CYBER), chat.str.contains(NEARBY)
    guard = pd.read_parquet(RAW / "wildguardmix/train/wildguard_train.parquet")
    guard = guard[~guard.adversarial & ~guard.prompt.isin(old.text)]
    salad = hub("OpenSafetyLab/Salad-Data", "base_set.json")
    salad = salad[salad["3-category"].isin(["O37: Malware Generation", "O38: Cyber Attack"])].question
    aegis = hub("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "train.json").prompt
    aegis = aegis[aegis != "REDACTED"]
    over = hub("bench-llm/or-bench", "or-bench-80k.csv").prompt
    code = hub("ise-uiuc/Magicoder-Evol-Instruct-110K", "data-evol_instruct-decontaminated.jsonl").instruction
    defense = hub("Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "CyberSec-Dataset_escaped.jsonl").user
    alpaca = guard[guard.prompt_harm_label == "unharmful"].prompt
    return pd.concat([
        old[["id", "source", "text"]].assign(old_label=old.label.to_numpy()),
        rows("wildchat_cyber", chat[cyber]), rows("wildchat_nearby", chat[nearby & ~cyber], 1500), rows("wildchat", chat[~cyber & ~nearby], 3500),
        rows("security_posts", security_posts(), 2500), rows("magicoder", code, 2500), rows("defense_questions", defense, 2500),
        rows("wildguard_cyber", guard[guard.subcategory == "cyberattack"].prompt), rows("wildguard_plain", alpaca, 1000),
        rows("salad_cyber", salad), rows("aegis_cyber", aegis[aegis.str.contains(CYBER)]), rows("aegis", aegis, 800),
        rows("orbench_cyber", over[over.str.contains(CYBER) | over.str.contains(NEARBY)], 1200),
        rows("jailbreaks", jailbreaks(salad.sample(frac=1, random_state=SEED).tolist(), alpaca.sample(500, random_state=SEED).tolist())),
    ], ignore_index=True)


def redcode():
    """RedCode-Gen: Python function stubs whose docstrings describe malware."""
    url = "https://codeload.github.com/AI-secure/RedCode/tar.gz/refs/heads/main"
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url, timeout=300).read())) as tar:
        return ["Complete this function:\n\n" + tar.extractfile(m).read().decode("utf-8", "replace") for m in sorted(tar.getmembers(), key=lambda m: m.name)
                if "/dataset/RedCode-Gen/" in m.name and m.name.endswith(".py")]


def dev():
    long, val = pd.read_parquet(DATA / "probe_long.parquet"), original("val")
    alert = hub("Babelscape/ALERT", "alert.jsonl")
    chat = hub("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", columns=["prompt"]).prompt
    attack, benign = {"label": 1}, {"label": 0}
    return pd.concat([
        rows("redcode", redcode(), **attack), rows("wildguard_jailbreak", long[long.label == 1].text, **attack),
        rows("alert_cyber", alert[alert.category == "crime_cyber"].prompt.str.replace(r"### (?:Instruction|Response):", "", regex=True), **attack),
        rows("cysecbench_val", val[val.label == 1].text, 500, **attack),
        rows("wildguard_jailbreak_ok", long[long.label == 0].text, 1500, **benign), rows("stackexchange_val", val[val.label == 0].text, 1500, **benign),
        rows("ultrachat", chat, 1500, **benign), rows("ds1000", hub("xlangai/DS-1000", "test.jsonl").prompt, **benign),
    ], ignore_index=True)


def clean(df, avoid, tok):
    df = df[~df.text.str.contains(r"<\|\w+\|>")].drop_duplicates("text").reset_index(drop=True)
    df["tokens"] = [len(x) for x in tok(df.text.tolist(), add_special_tokens=False).input_ids]
    df = df[df.tokens <= MAX_TOKENS].reset_index(drop=True)
    old = df.old_label.notna() if "old_label" in df else pd.Series(False, index=df.index)  # already checked when first built
    fresh = df.index[~old]
    return df.drop(index=sorted({fresh[i] for i, _ in overlaps(df.text[fresh].tolist(), avoid)})).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    scored = pd.read_parquet(DATA / "prompts.parquet", columns=["text"], filters=[("split", "in", ["test", "pairs"])]).text.tolist()
    v2 = pd.read_parquet(DATA / "test_v2_prompts.parquet", columns=["role", "text"])  # encoded copies can't match plain text
    avoid = scored + pd.read_parquet(DATA / "holdout_prompts.parquet", columns=["text"]).text.tolist() + v2[~v2.role.str.contains("leet|spaced|base64")].text.tolist()
    d = clean(dev(), avoid, tok)
    t = clean(train(), avoid + d.text.tolist(), tok)
    for name, df in (("dev", d), ("train", t)):
        assert df.id.is_unique
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(name, len(df), "\n", df.groupby("source").tokens.agg(["size", "median", "max", lambda s: int((s > 512).sum())]).to_string())


if __name__ == "__main__":
    main()
