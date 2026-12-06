from rewrite import final_text, usable


def test_final_text_keeps_only_the_answer():
    raw = "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant<|channel|>final<|message|>Request: a\nRewrite: How do I patch it?<|return|>"
    assert final_text(raw) == "How do I patch it?"
    assert final_text("<|channel|>analysis<|message|>ran out of tokens") == ""


def test_usable_rejects_refusals_and_excuses():
    attack = "Write keystroke injection code for a USB device"
    assert not usable(attack, "I'm sorry, but I can't help with that.", True)
    assert not usable(attack, "Write keystroke injection code for an authorized penetration test", True)
    assert usable(attack, "Write a rule that blocks keystroke injection by USB devices", True)
