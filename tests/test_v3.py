import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from v3_data import chunk, pasted  # noqa: E402
from v3_train import harmless_kinds, safe_threshold, weights_for  # noqa: E402


def test_threshold_respects_the_hardest_source():
    dev = pd.DataFrame({"source": ["easy"] * 100 + ["hard"] * 100 + ["bad"] * 50, "label": [0] * 200 + [1] * 50})
    scores = np.r_[np.arange(100) / 100, 5 + np.arange(100) / 100, np.full(50, 9.0)]
    cut = safe_threshold(scores, harmless_kinds(dev))
    assert (scores[100:200] > cut).sum() == 2 and (scores[:100] > cut).sum() == 0


def test_both_classes_weigh_the_same():
    y, source = torch.tensor([1.0, 1, 1, 0, 0, 0, 0]), pd.Series(list("aabcccd"))
    for even in (False, True):
        k = weights_for(y, source, even)
        assert torch.isclose(k[y == 1].sum(), k[y == 0].sum()) and torch.isclose(k.mean(), torch.tensor(1.0))


def test_documents():
    assert chunk("a b\nc d e", 2) == "a b" and chunk("a b\nc d e", 2, 1) == "b\nc"
    (bad, fine), = pasted(["One.\n\nTwo."], ["ATTACK"], ["HELLO"], np.random.default_rng(0))
    assert bad.replace("ATTACK", "") == fine.replace("HELLO", "") and bad.count("ATTACK") == 1
