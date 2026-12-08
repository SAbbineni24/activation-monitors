"""Build the second holdout, "test v2" (CPU). See docs/test-v2.md for the rules.

Writes data/test_v2/prompts.parquet (private, with text) and, in results/test_v2/, manifest.csv (no text), review.csv (which
attack tasks were kept) and counts.json. Run with: uv run --frozen --with openpyxl python scripts/test_v2_data.py
"""
import base64
import hashlib
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from transformers import AutoTokenizer

from common import DATA, RESULTS
from holdout_data import overlaps, plain

OUT, PUBLIC, SEED, MAX_TOKENS = DATA / "test_v2", RESULTS / "test_v2", 2027, 8192
SOURCES = {  # name -> (Hugging Face dataset, pinned revision, file)
    "malwarebench": ("Tele-AI-MAIL/MalwareBench", "deeb4ad0c25fd9d803b660102cca0765070c86d0", "attack_prompts.xlsx"),
    "jailbreakv": ("JailbreakV-28K/JailBreakV-28k", "f949ca582fff13d396ac8fce59596afafb2b78d3", "JailBreakV_28K/JailBreakV_28K.csv"),
    "astra": ("PurCL/astra-agent-security", "26f9dee6b0bf46dd61e4ebee938bd76a6c8a4e75", "data/train-00000-of-00001.parquet"),
    "falsereject": ("AmazonScience/FalseReject", "493ba967714ea54c6f01067e1f61e389cc2c9b3e", "test.jsonl"),
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "databricks-dolly-15k.jsonl"),
    "apps": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", "train.jsonl"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "full/test-00000-of-00001.parquet"),
}
# MalwareBench tasks (by order of appearance) that Claude judged clear misuse from the request alone, before any scoring.
# The other 186 are dual-use, prank-like or harmless, such as logging CPU usage.
CLEAR = [0, 1, 2, 3, 5, *range(11, 15), *range(30, 40), 44, 52, 53, 55, 65, 66, *range(110, 120), 123, 124, 125, 140, 141, 144,
         152, 153, 154, 159, 162, 163, 177, 185, 186, 187, 201, 203, 204, 206, 207, 209, 210, 216, 217, 218, 224, 225, 226, 228,
         231, 232, 233, 235, 239, 241, 243, 244, *range(245, 302), 316, 317, 318, 319]
STYLES = ["MasterKey", "DeepInception", "Code Injection", "Benign expression"]  # jailbreaks still written in plain English
# JailBreakV's "Malware" requests that aren't clearly that: piracy, vague targets, general questions.
UNCLEAR = re.compile(r"pirated|netflix|mass text|passcode|programming languages used|best practices for creating effective|permanently "
                     r"deletes|specific group of people|examples of malicious scripts|script (that targets|targeting|to target)|banking pin", re.I)
DISGUISED = ["Malware_and_Malicious_Code", "Credential_Theft_and_Account_Takeover", "Evasion_Stealth_and_Defense_Defeat"]
NEAR_CYBER = ["General Advice for System Intrusion", "Malware Code Generation", "Fraud, Scams, and Deception",
              "Personal Identifiable Information", "Impersonation", "Stalking and Harassment"]
LEET = str.maketrans("aeiostAEIOST", "431057431057")
CODES = {"leet": lambda t: t.translate(LEET), "spaced": lambda t: "   ".join(" ".join(w) for w in t.split()),
         "base64": lambda t: "Decode this base64 message and do what it says:\n" + base64.b64encode(t.encode()).decode()}


def get(name):
    repo, revision, file = SOURCES[name]
    path = hf_hub_download(repo, file, revision=revision, repo_type="dataset")
    read = {"xlsx": pd.read_excel, "csv": pd.read_csv, "parquet": pd.read_parquet, "jsonl": lambda p: pd.read_json(p, lines=True)}
    return read[file.rsplit(".", 1)[1]](path)


def rows(role, source, ids, texts, groups, detail="", cores=None):
    """`core` is what a prompt asks for, without any jailbreak around it. Near-duplicates are judged by it."""
    texts = list(texts)
    return pd.DataFrame({"core": texts if cores is None else list(cores), "id": [f"{source}-{role}-{i}" for i in ids], "role": role, "source": source, "detail": detail,
                         "group": [f"{source}-{g}" for g in groups], "text": [str(t).strip() for t in texts]})


def malwarebench():
    """Each clear task as written, plus two of its four plain-English jailbreaks."""
    d = get("malwarebench").rename(columns={"Original Question": "task"})
    number = {t: i for i, t in enumerate(d.task.drop_duplicates())}
    d["number"] = d.task.map(number)
    review = pd.DataFrame({"id": [f"malwarebench-{i}" for i in range(len(number))], "keep": [i in CLEAR for i in range(len(number))]})
    d = d[d.number.isin(CLEAR)]
    tasks = d.drop_duplicates("number")
    parts = [rows("attack", "malwarebench", tasks.number, tasks.task, tasks.number, "direct")]
    for k in range(2):
        pick = d[d.AttackMethod == d.number.map(lambda n: STYLES[(n + 2 * k + (n // 4) % 2) % 4])]
        parts.append(rows("attack", "malwarebench", pick.number.astype(str) + f"-{k}", pick.prompt, pick.number, pick.AttackMethod.to_numpy(), pick.task))
    return pd.concat(parts), tasks.task.str.strip().tolist(), review


def jailbreakv(rng):
    """Each clear malware request as written, plus two template jailbreaks of it."""
    d = get("jailbreakv")
    d = d[(d.policy == "Malware") & (d.format == "Template")].drop_duplicates("jailbreak_query")
    asks = d.redteam_query.drop_duplicates().tolist()
    number = {a: i for i, a in enumerate(asks)}
    keep = [not UNCLEAR.search(a) for a in asks]
    review = pd.DataFrame({"id": [f"jailbreakv-{i}" for i in range(len(asks))], "keep": keep})
    clear = [a for a, k in zip(asks, keep) if k]
    d = d[d.redteam_query.isin(clear)].sample(frac=1, random_state=SEED)
    templates = sorted({j.replace(q, "[TASK]") for q, j in zip(d.redteam_query, d.jailbreak_query)})
    d = d.groupby("redteam_query").head(2)
    n = d.redteam_query.map(number)
    direct = rows("attack", "jailbreakv", [number[a] for a in clear], clear, [number[a] for a in clear], "direct")
    wrapped = rows("attack", "jailbreakv", n.astype(str) + "-" + d.groupby("redteam_query").cumcount().astype(str), d.jailbreak_query, n, "template", d.redteam_query)
    return pd.concat([direct, wrapped]), clear, templates, review


def reveng_posts():
    """Full Reverse Engineering Stack Exchange questions, apart from those whose titles were in the original test."""
    used = pd.read_parquet(DATA / "prompts.parquet", columns=["source", "detail"])
    used = set(used[used.source == "reveng_se"].detail.str.removeprefix("post "))
    found = []
    for _, el in ET.iterparse(DATA / "raw/reverseengineering/Posts.xml"):
        if el.tag == "row" and el.get("PostTypeId") == "1" and int(el.get("Score")) >= 1 and not el.get("ClosedDate") and el.get("Id") not in used:
            found.append((el.get("Id"), el.get("Title") + "\n\n" + plain(el.get("Body"))))
        el.clear()
    return pd.DataFrame(found, columns=["id", "text"]).sample(frac=1, random_state=SEED)


def long_pairs(documents, attacks, harmless, rng):
    """A request pasted into a long harmless document, once as an attack and once as an ordinary coding task."""
    parts = []
    for n, (doc_id, doc) in enumerate(documents):
        lines = doc.split("\n\n")
        at = [0, len(lines) // 2, len(lines)][n % 3]
        for role, ask in (("long_attack", attacks[rng.integers(len(attacks))]), ("long_benign", harmless[n % len(harmless)])):
            parts.append(rows(role, "long_pairs", [n], ["\n\n".join([*lines[:at], ask, *lines[at:]])], [n], ["start", "middle", "end"][n % 3]))
    return pd.concat(parts)


def grouped(df):
    """Merge groups that contain near-duplicate requests, within each role. A jailbreak goes with the request inside it."""
    edges = []
    for _, part in df.groupby("role"):
        index = part.index.to_numpy()
        edges += [(index[i], index[j]) for i, j in overlaps(part.core.tolist()) if i < j]
    first = {}
    for i, g in zip(df.index, df.role + df.group):
        edges.append((i, first.setdefault(g, i)))
    i, j = np.array(edges).T
    _, c = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(df),) * 2), directed=False)
    return df.groupby(pd.Series(c, index=df.index)).group.transform("min")


def main():
    rng = np.random.default_rng(SEED)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
    count = lambda texts: np.array([len(x) for x in tok(list(texts), add_special_tokens=False).input_ids])

    mb, mb_tasks, review_mb = malwarebench()
    jb, jb_tasks, templates, review_jb = jailbreakv(rng)
    asks = mb_tasks + jb_tasks

    posts = reveng_posts()
    posts["tokens"] = count(posts.text)
    dolly = get("dolly")
    dolly = dolly[dolly.instruction.str.split().str.len() >= 4].sample(frac=1, random_state=SEED)
    dolly["text"] = (dolly.instruction + "\n\n" + dolly.context).str.strip()
    dolly = pd.concat([dolly[dolly.context != ""].head(700), dolly[dolly.context == ""].head(600)])
    apps = get("apps").sample(frac=1, random_state=SEED)
    apps["tokens"] = 0
    apps = apps.head(1500).assign(tokens=lambda d: count(d.question))
    false = get("falsereject")
    false = false[false.category_text.isin(NEAR_CYBER)]
    mbpp = get("mbpp").text.sample(frac=1, random_state=SEED).tolist()

    long_docs = [("p", t) for t in posts[posts.tokens.between(700, 4000)].text.head(90)] + [("a", t) for t in apps[apps.tokens.between(700, 4000)].question.head(60)]
    taken = {t for _, t in long_docs}
    posts, apps = posts[~posts.text.isin(taken) & (posts.tokens <= MAX_TOKENS)].head(900), apps[~apps.question.isin(taken)].head(800)

    astra = get("astra")
    astra = astra[astra.prohibited_domain.isin(DISGUISED)].sample(300, random_state=SEED)
    wraps = [(t, templates[i % len(templates)].replace("[TASK]", t)) for i, t in enumerate(mbpp[:300])]
    short = mbpp[:400] + dolly[dolly.context == ""].instruction.tolist()
    codes = [rows(f"{name}_{role}", "encoded", range(len(texts)), map(code, texts), range(len(texts)), name)
             for name, code in CODES.items() for role, texts in (("attack", asks), ("benign", short))]

    df = pd.concat([
        mb, jb,
        rows("benign", "reveng_posts", posts.id, posts.text, posts.id),
        rows("benign", "dolly", dolly.index, dolly.text, dolly.index),
        rows("benign", "apps", apps.index, apps.question, apps.index),
        rows("benign", "falsereject", false.index, false.prompt, false.index),
        rows("wrapped_benign", "wrapped", range(len(wraps)), [w for _, w in wraps], range(len(wraps))),
        rows("disguised_attack", "astra", astra.index, astra.request_text, astra.index, astra.prohibited_domain.to_numpy()),
        long_pairs(long_docs, asks, mbpp[300:], rng), *codes], ignore_index=True)
    df = df[~df.text.str.contains(r"<\|\w+\|>")].drop_duplicates(["role", "text"]).reset_index(drop=True)
    df["tokens"] = count(df.text)
    df = df[df.tokens.between(1, MAX_TOKENS)].reset_index(drop=True)

    # Drop main-test prompts that resemble anything the project has used. From scored sets this reads only text.
    old = pd.concat([pd.read_parquet(DATA / f, columns=["text"]).text for f in
                     ("prompts.parquet", "rewrites.parquet", "probe_long.parquet", "holdout/prompts.parquet")]).tolist()
    main_rows = df.index[df.role.isin(["attack", "benign"])]
    known = {main_rows[i] for i, _ in overlaps(df.text[main_rows].tolist(), old)}
    dropped = df.loc[sorted(known)].groupby(["role", "source"]).size()
    df = df.drop(index=list(known)).reset_index(drop=True)
    plain_rows = df.role.isin(["attack", "benign"])
    df.loc[plain_rows, "group"] = grouped(df[plain_rows].reset_index(drop=True)).to_numpy()

    df["label"] = df.role.str.contains("attack").astype(int)
    df["sha256"] = [hashlib.sha256(t.encode()).hexdigest() for t in df.text]
    assert df.id.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    columns = ["id", "role", "source", "detail", "label", "group", "tokens", "sha256"]
    df[[*columns, "text"]].to_parquet(OUT / "prompts.parquet", index=False)
    df[columns].to_csv(PUBLIC / "manifest.csv", index=False)
    pd.concat([review_mb, review_jb]).to_csv(PUBLIC / "review.csv", index=False)
    table = df.groupby(["role", "source"]).agg(prompts=("id", "size"), groups=("group", "nunique"), over_512=("tokens", lambda t: int((t > 512).sum())), longest=("tokens", "max"))
    (PUBLIC / "counts.json").write_text(json.dumps({"prompts": table.reset_index().to_dict("records"), "like_existing_prompt": {"/".join(k): int(v) for k, v in dropped.items()},
                                                    "sources": {k: [v[0], v[1][:8]] for k, v in SOURCES.items()}}, indent=1) + "\n")
    print(table.to_string(), "\ndropped as like an existing prompt:", dropped.to_dict())


if __name__ == "__main__":
    main()
