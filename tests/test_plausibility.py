"""Unit tests for Component 6 (Statistical Plausibility):

    python -m pytest tests -q
"""
import pytest

from src.components.plausibility import build_sp_inputs, sp_batch, sp_score


class FakeLLM:

    def __init__(self, lps):
        self.lps = lps
        self.calls = []

    def token_logprobs(self, context, continuation):
        self.calls.append((context, continuation))
        return list(self.lps)


class ConstantPerTokenLLM:
    def __init__(self, lp):
        self.lp = lp

    def token_logprobs(self, context, continuation):
        return [self.lp] * len(continuation.split())


# ------------------------------------------------------------------ Eq. 3.10
def test_sp_is_the_mean_token_logprob():
    s = sp_score(FakeLLM([-1.0, -2.0, -3.0]), "H", "E", "O")
    assert s.SP == pytest.approx(-2.0)
    assert s.sum_logprob == pytest.approx(-6.0)
    assert s.n_tokens == 3


def test_length_normalisation_removes_length_bias():
    llm = ConstantPerTokenLLM(-2.0)
    short = sp_score(llm, "slipped on stairs", "E", "O")
    long = sp_score(llm, "slipped on the old wet stairs while leaving the house", "E", "O")
    assert short.SP == pytest.approx(long.SP) == pytest.approx(-2.0)
    assert long.sum_logprob < short.sum_logprob


def test_better_tokens_give_higher_sp():
    good = sp_score(FakeLLM([-0.5, -0.4]), "H", "E", "O")
    bad = sp_score(FakeLLM([-6.0, -7.0]), "H", "E", "O")
    assert good.SP > bad.SP


# ------------------------------------------------------------------ prompt construction
def test_template_order_and_boundary():
    ctx, cont = build_sp_inputs("Zoe left home.", "Zoe broke her arm.", "She slipped.")
    assert ctx == "BEGINNING: Zoe left home.\nENDING: Zoe broke her arm.\nHYPOTHESIS:"
    assert ctx.index("Zoe left home.") < ctx.index("Zoe broke her arm.")
    assert ctx.endswith(":") and cont == " She slipped."
    assert "She slipped." not in ctx


def test_swapping_E_and_O_changes_the_context():
    a, _ = build_sp_inputs("first", "second", "h")
    b, _ = build_sp_inputs("second", "first", "h")
    assert a != b


def test_inputs_are_stripped_and_validated():
    ctx, cont = build_sp_inputs("  E  ", "  O  ", "  H  ")
    assert "BEGINNING: E\n" in ctx and cont == " H"
    with pytest.raises(ValueError):
        build_sp_inputs("E", "O", "   ")


def test_llm_receives_exactly_the_template_output():
    llm = FakeLLM([-1.0])
    sp_score(llm, "She slipped.", "Zoe left home.", "Zoe broke her arm.")
    assert llm.calls == [build_sp_inputs("Zoe left home.", "Zoe broke her arm.", "She slipped.")]


# ------------------------------------------------------------------ batching / errors
def test_batch_order_and_length_checks():
    llm = FakeLLM([-1.0, -3.0])
    out = sp_batch(llm, ["h1", "h2"], ["e1", "e2"], ["o1", "o2"])
    assert len(out) == 2 and len(llm.calls) == 2
    assert llm.calls[0][1].strip() == "h1" and llm.calls[1][1].strip() == "h2"
    with pytest.raises(ValueError):
        sp_batch(llm, ["h"], ["e", "e2"], ["o"])
    assert sp_batch(llm, [], [], []) == []


def test_no_scored_tokens_raises():
    with pytest.raises(ValueError):
        sp_score(FakeLLM([]), "H", "E", "O")