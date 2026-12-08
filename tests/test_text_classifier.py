import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from v3_text_classifier_report import decide  # noqa: E402


def test_decision_rule():
    ahead, tied, vague = [.1, .02, .2], [0, -.04, .04], [.02, -.03, .07]
    assert decide([ahead, ahead]) == "the activations help"
    assert decide([tied, tied]) == "the training data explains it"
    assert decide([ahead, tied]) == decide([vague, vague]) == "unclear"
