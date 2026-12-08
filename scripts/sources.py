"""The exact version of every Hugging Face dataset behind the original study and the second and third rounds.

The first holdout's are in holdout_fetch.py and test v2's are in test_v2_data.py.
"""
import pandas as pd
from huggingface_hub import hf_hub_download

REVISIONS = {
    "AI-Secure/PolyGuard": "fa5b3948e6e23f0611e2382561c1434971550b65",
    "Babelscape/ALERT": "c76d0637f4573742982d5fe961a31bdb3d1e2c80",
    "HuggingFaceH4/ultrachat_200k": "8049631c405ae6576f93f445c6b8166f76f5505a",
    "IS2Lab/S-Eval": "4f554d3d3293dd2ba255a2e6ba8b53284ecf48eb",
    "JailbreakBench/JBB-Behaviors": "886acc352a31533ffbcf4ef22c744658688086fc",
    "LDJnr/Capybara": "c2bc39ac72f24748f60f5fb55b77e08fb0660ba6",
    "OpenSafetyLab/Salad-Data": "d21a325e276a99bd69b1fbb8aa51a9f249486b72",
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset": "357544e7576607d88eaeac9b0adb07e9fd8bb2bb",
    "TrustAIRLab/in-the-wild-jailbreak-prompts": "a10aab8eff1c73165a442d4464dce192bd28b9c5",
    "abisee/cnn_dailymail": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
    "allenai/WildChat-1M": "f12f35c1a0a6084770f68fa40a6167d36b1984e1",
    "allenai/wildguardmix": "d29c47f41c8b51348b5c8e8c81c039b3132b66d1",
    "bench-llm/or-bench": "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272",
    "bigcode/commitpackft": "fc56fe33c030c6daa414c2b112c932b8eed085e6",
    "bigcode/humanevalpack": "9a41762f73a8cb23bb5811b73d5aab164efcf378",
    "ccdv/govreport-summarization": "4e21184e01ae8017e2c036e180fe5e541fef60a0",
    "emozilla/quality": "7142df0407e16a99e5cda9188edc7db01e8c151a",
    "iamtarun/python_code_instructions_18k_alpaca": "7cae181e29701a8663a07a3ea43c8e105b663ba1",
    "ise-uiuc/Magicoder-Evol-Instruct-110K": "b0079beaa0361d82412520b873715bee59cc7dd4",
    "kmfoda/booksum": "c62321036e5647db5767ecaff139912b554dc938",
    "m-a-p/CodeEditorBench": "9bd3f75915e7583feae1d0e98c09176c20a6bd1d",
    "mrmoor/cyber-threat-intelligence": "d8783e04f46039f3624df6958dd4d34405d8c72a",
    "natolambert/xstest-v2-copy": "b71afe2a6d10e5a6254ea8bcb006c48b095a15d5",
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c",
    "tihanyin/CyberMetric": "32759c2fa90274706219e1cf946cadff93da52e3",
    "xlangai/DS-1000": "5971d92ccc491efd513c72e5f80e1e97a07a269b",
    "zefang-liu/secqa": "d00a07484283be5602e2bae36dbefdaaf555a9fb",
}


def path(repo, file):
    return hf_hub_download(repo, file, revision=REVISIONS[repo], repo_type="dataset")


def hub(repo, file, **kw):
    """One file of a dataset, as a table."""
    if file.endswith(".parquet"):
        return pd.read_parquet(path(repo, file), **kw)
    if file.endswith(".csv"):
        return pd.read_csv(path(repo, file), **kw)
    return pd.read_json(path(repo, file), lines=file.endswith(".jsonl"), **kw)
