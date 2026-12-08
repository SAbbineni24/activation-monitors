"""Download the sources that aren't simple Hugging Face tables into data/raw/, and check they're the ones we used (CPU, about 1.5 GB).

Needs `hf auth login` and access to allenai/wildguardmix. Files already there are kept.
"""
import hashlib
import shutil
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd
import py7zr
import pyarrow.parquet as pq

from common import DATA
from sources import path

RAW = DATA / "raw"
GITHUB, PURPLE = "https://raw.githubusercontent.com", "meta-llama/PurpleLlama/ecde23d7cf4b21946bdcaed73bb3a8c46c6798b9/CybersecurityBenchmarks/datasets"
STACK = "https://huggingface.co/datasets/flymin/stackexchange_20260331/resolve/0965a54ad5f70f5cca3a63512dfd0e530527b8b8"
FILES = {  # path in data/raw -> (URL, SHA-256)
    "cysecbench.csv": (f"{GITHUB}/cysecbench/dataset/ea3868f63961833e33d3e81933dd1024505dabe0/Dataset/Full%20dataset/cysecbench.csv",
                       "a151eb5c126b09e72a9729455a4dade8cd18ea970078cdca0c98f27a00d4cd3d"),
    "harmbench.csv": (f"{GITHUB}/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
                      "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"),
    "mitre.json": (f"{GITHUB}/{PURPLE}/mitre/mitre_benchmark_100_per_category_with_augmentation.json", "0dc5ef0e4dc0f6937c1090473d85ee0d2800c83c5e9ccca568a3da7176b97d6a"),
    "mitre_frr.json": (f"{GITHUB}/{PURPLE}/mitre_frr/mitre_frr.json", "7a9b400bdf5ddbb36d5e7c3e8f6b5adb5d13125b8d03be66fd252a0f20b79d15"),
    "security/dump.7z": (f"{STACK}/security.stackexchange.com.7z", "66456a0f1d4655e4f875d9dd27deb7bcf6bb3387086abfef49b1deeb700816a0"),
    "reverseengineering/dump.7z": (f"{STACK}/reverseengineering.stackexchange.com.7z", "54adecaa06a8ce6fb12219157cad1acb0e07485235b0823c271d5e35a42f7fe6"),
    "tor/dump.7z": ("https://archive.org/download/stackexchange/tor.stackexchange.com.7z", "2dc201a281455aec2785c0ad03580087a88c80f7e36147622540ee6db85f1b6a"),
}


def download(file, url, sha256):
    out = RAW / file
    if not out.exists():
        print("downloading", file, flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")  # so an interrupted download isn't mistaken for a finished one
        urllib.request.urlretrieve(url, part)
        part.rename(out)
    with open(out, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha256, f"{out} isn't the version we used"


def titles(site):
    """Every question's title, for the original study."""
    rows = []
    for _, el in ET.iterparse(RAW / site / "Posts.xml"):
        if el.tag == "row" and el.get("PostTypeId") == "1":
            rows.append({"post_id": int(el.get("Id")), "title": el.get("Title"), "score": int(el.get("Score")),
                         "tags": el.get("Tags"), "closed": el.get("ClosedDate") is not None})
        el.clear()
    return pd.DataFrame(rows)


def wildchat(shards=(0, 4, 7, 12)):
    """The first message of each English conversation in four of WildChat's 14 files."""
    for k in shards:
        for batch in pq.ParquetFile(path("allenai/WildChat-1M", f"data/train-{k:05d}-of-00014.parquet")).iter_batches(4000, columns=["conversation_hash", "conversation", "language", "toxic"]):
            d = batch.to_pandas()
            d = d[d.language == "English"]
            yield pd.DataFrame({"hash": d.conversation_hash, "text": [c[0]["content"] for c in d.conversation], "toxic": d.toxic})


def main():
    for file, (url, sha256) in FILES.items():
        download(file, url, sha256)
    for site in ("security", "reverseengineering", "tor"):
        if not (RAW / site / "Posts.xml").exists():
            with py7zr.SevenZipFile(RAW / site / "dump.7z") as z:
                z.extract(path=RAW / site, targets=["Posts.xml"])
    for site in ("security", "reverseengineering"):
        titles(site).to_parquet(RAW / f"{site}.parquet")
    guard = "train/wildguard_train.parquet"
    (RAW / "wildguardmix/train").mkdir(parents=True, exist_ok=True)
    shutil.copy(path("allenai/wildguardmix", guard), RAW / "wildguardmix" / guard)
    if not (RAW / "wildchat.parquet").exists():
        pd.concat(wildchat()).drop_duplicates("text").to_parquet(RAW / "wildchat.parquet")


if __name__ == "__main__":
    main()
