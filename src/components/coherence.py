"""Component 1: Coherence C(H, E, O)"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Protocol, Sequence


class SupportsEntailment(Protocol):
    def p_entail_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


@dataclass(frozen=True)
class CoherenceScore:
    C: float
    ent_H_E: float
    ent_H_O: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


def coherence_from_entailments(ent_h_e: float, ent_h_o: float) -> float:
    return math.sqrt(_clip01(ent_h_e) * _clip01(ent_h_o))


def coherence_batch(
    nli: SupportsEntailment,
    H: Sequence[str],
    E: Sequence[str],
    O: Sequence[str],
) -> list[CoherenceScore]:
    n = len(H)
    if not (len(E) == n and len(O) == n):
        raise ValueError(f"H, E, O must have the same length, got {n}, {len(E)}, {len(O)}")
    if n == 0:
        return []

    pairs = [(h, e) for h, e in zip(H, E)] + [(h, o) for h, o in zip(H, O)]
    probs = nli.p_entail_batch(pairs)
    ent_e, ent_o = probs[:n], probs[n:]
    return [
        CoherenceScore(C=coherence_from_entailments(pe, po), ent_H_E=_clip01(pe), ent_H_O=_clip01(po))
        for pe, po in zip(ent_e, ent_o)
    ]


def coherence(nli: SupportsEntailment, H: str, E: str, O: str) -> CoherenceScore:
    return coherence_batch(nli, [H], [E], [O])[0]