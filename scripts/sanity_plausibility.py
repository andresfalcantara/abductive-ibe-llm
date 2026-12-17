"""Phase 8 sanity check for Statistical Plausibility with a REAL LLM.

    python -m scripts.sanity_plausibility
    python -m scripts.sanity_plausibility --llm Qwen/Qwen2.5-1.5B
    python -m scripts.sanity_plausibility --dataset 100

"""
from __future__ import annotations

import argparse

import pandas as pd

from src.components.plausibility import sp_batch
from src.config import PROCESSED_DATASET_PATH
from src.models.llm import LLM

E = "Zoe left home at 7am."
O = "Zoe arrived at the hospital with a broken arm."

CASES = [
    ("fluent, on topic", "Zoe slipped on the stairs while leaving."),
    ("same words, shuffled", "stairs the slipped on while Zoe leaving."),
    ("fluent, off topic", "The stock market closed higher on Tuesday."),
]

RAIN_VS_SLIP = [
    ("A: rain (statistically 'associated')", "It rained heavily that morning."),
    ("B: slipped (causal mechanism)", "Zoe slipped on the stairs while leaving."),
]

LENGTH_PAIR = [
    ("short", "Zoe slipped on the stairs."),
    ("long", "Zoe slipped on the wet stairs of her old building while she was leaving for work."),
]


def run(llm, cases):
    return sp_batch(llm, [h for _, h in cases], [E] * len(cases), [O] * len(cases))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", type=int, default=0, help="N alphaNLI scoring units for descriptive stats")
    args = ap.parse_args()

    llm = LLM(args.llm)
    print(f"model={args.llm}\n")

    print(f"{'case':<40}{'SP':>8}{'sum':>9}{'tokens':>8}")
    scores = run(llm, CASES)
    for (lab, _), s in zip(CASES, scores):
        print(f"{lab:<40}{s.SP:>8.3f}{s.sum_logprob:>9.2f}{s.n_tokens:>8}")
    by = {lab: s for (lab, _), s in zip(CASES, scores)}
    assert all(s.SP <= 0 for s in scores), "mean log-probabilities must be <= 0"
    assert by["fluent, on topic"].SP > by["same words, shuffled"].SP, "fluent text should beat its shuffled version"
    assert by["fluent, on topic"].SP > by["fluent, off topic"].SP, "on-topic text should beat off-topic text"
    print("\nhand-crafted sanity checks passed")

    print("\nthesis example (not asserted):")
    for (lab, _), s in zip(RAIN_VS_SLIP, run(llm, RAIN_VS_SLIP)):
        print(f"  {lab:<42} SP={s.SP:.3f}")

    print("\nlength normalisation (not asserted):")
    for (lab, _), s in zip(LENGTH_PAIR, run(llm, LENGTH_PAIR)):
        print(f"  {lab:<6} tokens={s.n_tokens:<3} sum={s.sum_logprob:>7.2f}   mean (SP)={s.SP:.3f}")

    if args.dataset:
        df = pd.read_parquet(PROCESSED_DATASET_PATH).head(args.dataset)
        res = sp_batch(llm, df["H"].tolist(), df["E"].tolist(), df["O"].tolist(), progress=True)
        sp = pd.Series([r.SP for r in res])
        n = pd.Series([r.n_tokens for r in res])
        tot = pd.Series([r.sum_logprob for r in res])
        print(f"\nSP over the first {len(sp)} alphaNLI scoring units (descriptive only):")
        print(f"  mean={sp.mean():.3f}  std={sp.std():.3f}  min={sp.min():.3f}  max={sp.max():.3f}")
        print(f"  Spearman(SP, n_tokens)           = {sp.corr(n, method='spearman'):+.3f}   (normalised)")
        print(f"  Spearman(sum logprob, n_tokens)  = {tot.corr(n, method='spearman'):+.3f}   (raw total: length bias)")


if __name__ == "__main__":
    main()