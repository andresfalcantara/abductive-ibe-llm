"""Unit tests for Component 1 (Coherence):

Run from the project root:
    python -m pytest tests -q
"""
import itertools
import math

import pytest

from src.components.coherence import coherence, coherence_batch, coherence_from_entailments


class FakeNLI:

    def __init__(self, table):
        self.table = table
        self.calls = []

    def p_entail_batch(self, pairs):
        self.calls.append(list(pairs))
        return [self.table[p] for p in pairs]


def test_both_entailed_scores_high():
    assert coherence_from_entailments(0.9, 0.9) == pytest.approx(0.9)


def test_neither_entailed_scores_near_zero():
    assert coherence_from_entailments(0.01, 0.01) == pytest.approx(0.01)
    assert coherence_from_entailments(0.0, 0.0) == 0.0


def test_only_one_entailed_is_low_not_moderate():
    c = coherence_from_entailments(0.95, 0.01)
    arithmetic = (0.95 + 0.01) / 2
    assert c < 0.11
    assert c < arithmetic / 4
    assert coherence_from_entailments(0.99, 0.0) == 0.0


def test_penalizes_imbalance_for_a_fixed_sum():
    assert coherence_from_entailments(0.5, 0.5) > coherence_from_entailments(0.9, 0.1)
    assert coherence_from_entailments(0.9, 0.1) > coherence_from_entailments(0.99, 0.01)


def test_symmetric_and_in_unit_interval_and_monotone():
    grid = [0.0, 0.05, 0.3, 0.5, 0.8, 1.0]
    for a, b in itertools.product(grid, grid):
        c = coherence_from_entailments(a, b)
        assert 0.0 <= c <= 1.0
        assert c == pytest.approx(coherence_from_entailments(b, a))
    for a, b in itertools.product(grid, grid):
        for hi in grid:
            if hi >= a:
                assert coherence_from_entailments(hi, b) >= coherence_from_entailments(a, b) - 1e-12


def test_out_of_range_inputs_are_clipped_not_crashing():
    assert coherence_from_entailments(1.0000001, -1e-9) == 0.0
    assert coherence_from_entailments(1.0000001, 1.0) == 1.0


def test_premise_is_always_H_and_one_batched_call():
    table = {
        ("h1", "e1"): 0.9, ("h2", "e2"): 0.2,
        ("h1", "o1"): 0.4, ("h2", "o2"): 0.8,
    }
    nli = FakeNLI(table)
    out = coherence_batch(nli, ["h1", "h2"], ["e1", "e2"], ["o1", "o2"])
    assert len(nli.calls) == 1
    assert nli.calls[0] == [("h1", "e1"), ("h2", "e2"), ("h1", "o1"), ("h2", "o2")]
    assert out[0].ent_H_E == 0.9 and out[0].ent_H_O == 0.4
    assert out[0].C == pytest.approx(math.sqrt(0.9 * 0.4))
    assert out[1].C == pytest.approx(math.sqrt(0.2 * 0.8))


def test_single_triple_wrapper():
    nli = FakeNLI({("h", "e"): 0.64, ("h", "o"): 1.0})
    s = coherence(nli, "h", "e", "o")
    assert s.C == pytest.approx(0.8) and s.to_dict() == {"C": s.C, "ent_H_E": 0.64, "ent_H_O": 1.0}


def test_empty_and_mismatched_inputs():
    assert coherence_batch(FakeNLI({}), [], [], []) == []
    with pytest.raises(ValueError):
        coherence_batch(FakeNLI({}), ["h"], ["e", "e2"], ["o"])