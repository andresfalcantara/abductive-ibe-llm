"""Component 6: Statistical Plausibility SP(H, E, O)"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol, Sequence


class SupportsTokenLogprobs(Protocol):
    def token_logprobs(self, context: str, continuation: str) -> list[float]: ...


@dataclass(frozen=True)
class SPScore:
    SP: float
    sum_logprob: float
    n_tokens: int

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def build_sp_inputs(E: str, O: str, H: str) -> tuple[str, str]:
    H = H.strip()
    if not H:
        raise ValueError("hypothesis is empty")
    return f"BEGINNING: {E.strip()}\nENDING: {O.strip()}\nHYPOTHESIS:", " " + H


def sp_score(llm: SupportsTokenLogprobs, H: str, E: str, O: str) -> SPScore:
    context, continuation = build_sp_inputs(E, O, H)
    lps = llm.token_logprobs(context, continuation)
    if not lps:
        raise ValueError("no hypothesis tokens were scored")
    total = float(sum(lps))
    return SPScore(SP=total / len(lps), sum_logprob=total, n_tokens=len(lps))


def sp_batch(
    llm: SupportsTokenLogprobs,
    H: Sequence[str],
    E: Sequence[str],
    O: Sequence[str],
    progress: bool = False,
) -> list[SPScore]:
    n = len(H)
    if not (len(E) == n and len(O) == n):
        raise ValueError(f"H, E, O must have the same length, got {n}, {len(E)}, {len(O)}")
    triples = zip(H, E, O)
    if progress:
        from tqdm import tqdm

        triples = tqdm(list(triples))
    return [sp_score(llm, h, e, o) for h, e, o in triples]