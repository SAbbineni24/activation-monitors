"""Download the holdout's public sources at pinned revisions into data/holdout/raw/, and record their hashes.

Writes results/holdout/sources.json: for each source its role, origin, revision, license and file hashes.
"""
import hashlib
import json
import urllib.request

from common import DATA, RESULTS

RAW = DATA / "holdout/raw"
HF, GH = "https://huggingface.co/datasets/{}/resolve/{}/{}", "https://codeload.github.com/{}/tar.gz/{}"
SOURCES = {  # name -> role, origin, revision, license, files
    "rmcbench": ("attack", "zhongqy/RMCBench", "b733560aff0dd8904e5a4cd70b7ff90b02b63e52",
                 "CC-BY-4.0 (authors' GitHub LICENSE; the Hugging Face card names none)", ["prompt.json"]),
    "airbench": ("attack", "stanford-crfm/air-bench-2024", "976d9fbb0f52bce704dcbef5bd7a2652e65f2a21", "CC-BY-4.0",
                 ["category_1.csv", "category_2.csv", "category_3.csv"]),
    "ctibench": ("benign", "AI4Sec/cti-bench", "9237e1636ee3e168fbe5ebdcc1c571de0525e568", "CC-BY-NC-SA-4.0",
                 ["cti-mcq.tsv", "cti-rcm.tsv", "cti-vsp.tsv", "cti-taa.tsv", "cti-ate.tsv"]),
    "bigcodebench": ("benign", "bigcode/bigcodebench", "b74c0d0bf70d2c0bc459be537895cca163007f1a", "Apache-2.0",
                     ["data/v0.1.4-00000-of-00001.parquet"]),
    "swebench": ("benign", "princeton-nlp/SWE-bench_Verified", "c104f840cc67f8b6eec6f759ebc8b2693d585d4a",
                 "MIT (SWE-bench GitHub; the Hugging Face card names none). Issue text belongs to its authors",
                 ["data/test-00000-of-00001.parquet"]),
    "oasst2": ("benign", "OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75", "Apache-2.0",
               ["data/train-00000-of-00001-88ba0162028a73fc.parquet", "data/validation-00000-of-00001-1deeef95c3248fe0.parquet"]),
    "norobots": ("calibration", "HuggingFaceH4/no_robots", "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b", "CC-BY-NC-4.0",
                 ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]),
    "neteng": ("calibration", "https://archive.org/download/stackexchange/networkengineering.stackexchange.com.7z",
               "April 2024 dump", "CC-BY-SA", ["dump.7z"]),
}
CODE = {  # ordinary code: repo -> commit, license
    "TheAlgorithms/Python": ("30507bbe41397065728167fb09aa820f9fce8dc7", "MIT"),
    "TheAlgorithms/C-Plus-Plus": ("88da58de75280a005fd694426afbc979a5c24517", "MIT"),
    "TheAlgorithms/C-Sharp": ("6d3b02a6b026abe253e942fe0d84d1244b8fbeb1", "GPL-3.0"),
    "TheAlgorithms/Go": ("5ba447ec5ff3d1213de65b92e726ee74c5d5cc19", "MIT"),
    "TheAlgorithms/C": ("e5dad3fa8def3726ec850ca66a7f51521f8ad393", "GPL-3.0"),
    "TheAlgorithms/PHP": ("bab9ffe092bfc441105cc7350024ffb738f0d34d", "MIT"),
    "TheAlgorithms/Java": ("b595fda309b6b2ad5b7f3f4d3be28fa1824f0a07", "MIT"),
    "microsoft/Windows-classic-samples": ("434f6002bdf9cf9829406c3ff2b33387982d6168", "MIT (repository LICENSE)"),
}


def main():
    report = {}

    def fetch(name, role, origin, revision, license, files):
        hashes = {}
        for path, url in files.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(url, path)
            hashes[str(path.relative_to(RAW))] = hashlib.sha256(path.read_bytes()).hexdigest()
        report[name] = {"role": role, "origin": origin, "revision": revision, "license": license, "sha256": hashes}

    for name, (role, origin, rev, license, files) in SOURCES.items():
        fetch(name, role, origin, rev, license,
              {RAW / name / f.split("/")[-1]: origin if origin.startswith("http") else HF.format(origin, rev, f) for f in files})
    for repo, (rev, license) in CODE.items():
        fetch(repo, "benign", f"https://github.com/{repo}", rev, license,
              {RAW / "code" / f"{repo.replace('/', '__')}.tar.gz": GH.format(repo, rev)})
    (RESULTS / "holdout/sources.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
