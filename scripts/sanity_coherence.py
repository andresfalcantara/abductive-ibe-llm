"""Sanity check for Coherence with the REAL NLI model"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.components.coherence import coherence_batch
from src.config import PROCESSED_DATASET_PATH, PROJECT_ROOT
from src.models.nli import DEFAULT_NLI_MODEL, NLI

HAND_CRAFTED = [
    ("both entailed", "A man is playing a red guitar on a stage.",
     "A man is playing a guitar.", "A man is on a stage."),
    ("only E entailed", "A man is playing a red guitar.",
     "A man is playing a guitar.", "The crowd was cheering loudly."),
    ("only O entailed", "A man is playing a red guitar.",
     "The crowd was cheering loudly.", "A man is playing a guitar."),
    ("neither entailed", "A man is playing a red guitar.",
     "A woman is cooking dinner.", "The crowd was cheering loudly."),
]

ABDUCTIVE_EXAMPLE = (
    "Zoe slipped on the stairs while leaving.",
    "Zoe left home at 7am.",
    "Zoe arrived at the hospital with a broken arm.",
)


def load_locked() -> dict:
    path = PROJECT_ROOT / "configs" / "locked_config.yaml"
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> None:
    cfg = load_locked()
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default=cfg.get("nli_model", DEFAULT_NLI_MODEL))
    ap.add_argument("--nli-revision", default=cfg.get("nli_revision"))
    ap.add_argument("--dataset", type=int, default=0, help="N alphaNLI scoring units for the distribution check")
    args = ap.parse_args()

    nli = NLI(args.nli, revision=args.nli_revision)

    labels = [x[0] for x in HAND_CRAFTED]
    scores = coherence_batch(nli, [x[1] for x in HAND_CRAFTED], [x[2] for x in HAND_CRAFTED], [x[3] for x in HAND_CRAFTED])
    print(f"{'case':<18}{'Ent(H->E)':>10}{'Ent(H->O)':>10}{'C':>8}")
    for lab, s in zip(labels, scores):
        print(f"{lab:<18}{s.ent_H_E:>10.3f}{s.ent_H_O:>10.3f}{s.C:>8.3f}")
    by = dict(zip(labels, scores))

    assert all(0.0 <= s.C <= 1.0 for s in scores)
    assert by["both entailed"].C > 0.7, "strong entailment of both should give a high C"
    assert by["neither entailed"].C < 0.1, "entailing neither should give C near 0"
    for one in ("only E entailed", "only O entailed"):
        assert by[one].C < 0.2, f"{one}: entailing a single observation should give a LOW C"
        assert by[one].C < 0.5 * by["both entailed"].C
    print("\nhand-crafted sanity checks passed")

    h, e, o = ABDUCTIVE_EXAMPLE
    z = coherence_batch(nli, [h], [e], [o])[0]
    print(f"\nabductive example (not asserted): Ent(H->E)={z.ent_H_E:.3f}  Ent(H->O)={z.ent_H_O:.3f}  C={z.C:.3f}")

    if args.dataset:
        df = pd.read_parquet(PROCESSED_DATASET_PATH).head(args.dataset)
        res = coherence_batch(nli, df["H"].tolist(), df["E"].tolist(), df["O"].tolist())
        c = np.array([r.C for r in res])
        q = np.quantile(c, [0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"\nC over the first {len(c)} alphaNLI scoring units (distribution only):")
        print("  quantiles 10/25/50/75/90 :", " ".join(f"{x:.3f}" for x in q))
        print(f"  share with C < 0.01      : {100 * np.mean(c < 0.01):.1f}%")
        print(f"  share with C < 0.10      : {100 * np.mean(c < 0.10):.1f}%")


if __name__ == "__main__":
    main()