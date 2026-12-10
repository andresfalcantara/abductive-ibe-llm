"""Batch runner: extract G(H) for every scoring unit.

Run from the project root:
    python -m scripts.extract_graphs --model Qwen/Qwen2.5-1.5B-Instruct --sample 30 --seed 0   # pilot
    python -m scripts.extract_graphs                                                            # all, model from YAML
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from src.config import GRAPHS_DIR, PROCESSED_DATASET_PATH, PROJECT_ROOT
from src.extraction.pipeline import extract_graph
from src.extraction.prompt import PROMPT_VERSION


def load_locked() -> dict:
    path = PROJECT_ROOT / "configs" / "locked_config.yaml"
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class LazyEnt:

    def __init__(self, model_name: str, revision: Optional[str]) -> None:
        self.model_name, self.revision, self._nli = model_name, revision, None

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._nli is None:
            from src.models.nli import NLI

            print(f"\n[cycle found] loading NLI model {self.model_name} ...")
            self._nli = NLI(self.model_name, revision=self.revision)
        return self._nli.p_entail_batch(pairs)


def done_keys(path: Path) -> set[tuple[int, str]]:
    keys: set[tuple[int, str]] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    keys.add((int(r["instance_id"]), r["hyp_slot"]))
    return keys


def summarize(path: Path) -> None:
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    if not recs:
        return
    n = len(recs)
    ok = [r for r in recs if r["json_ok"]]
    pct = lambda k: f"{100 * k / n:.1f}%"
    print(f"\n=== {path.name}: {n} records ===")
    print(f"  valid JSON      : {pct(len(ok))}")
    print(f"  non-trivial     : {pct(sum(r['non_trivial'] for r in recs))}   (|V|>=2 and |E|>=1)")
    print(f"  had cycles      : {pct(sum(1 for r in ok if r['n_cycles']))}")
    if ok:
        print(f"  mean nodes/edges: {sum(r['n_nodes'] for r in ok) / len(ok):.2f} / {sum(r['n_edges'] for r in ok) / len(ok):.2f}")


def main() -> None:
    cfg = load_locked()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="overrides extraction_llm from the YAML")
    ap.add_argument("--sample", type=int, default=None, help="random subset of N instances (pilot)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_name = args.model or cfg.get("extraction_llm")
    if not model_name:
        raise SystemExit("extraction_llm is null in locked_config.yaml (it is chosen in Phase 10). Pass --model.")

    df = pd.read_parquet(PROCESSED_DATASET_PATH)
    ids = sorted(int(i) for i in df["instance_id"].unique())
    if args.sample:
        ids = sorted(random.Random(args.seed).sample(ids, args.sample))
    df = df[df["instance_id"].isin(ids)].sort_values(["instance_id", "hyp_slot"])

    tag = model_name.replace("/", "__")
    out = Path(args.out) if args.out else GRAPHS_DIR / f"{tag}__{PROMPT_VERSION}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done = done_keys(out)
    todo = [r for r in df.to_dict("records") if (int(r["instance_id"]), r["hyp_slot"]) not in done]
    print(f"{len(df)} scoring units selected, {len(done)} already done, {len(todo)} to run -> {out}")

    if todo:
        from src.models.llm import LLM

        llm = LLM(model_name)
        ent = LazyEnt(cfg.get("nli_model", "dleemiller/finecat-nli-dbv3-l"), cfg.get("nli_revision"))
        with out.open("a", encoding="utf-8") as f:
            for r in tqdm(todo):
                try:
                    res = extract_graph(llm, r["E"], r["H"], r["O"], ent_batch=ent,
                                        max_new_tokens=args.max_new_tokens)
                except Exception as e:
                    tqdm.write(f"[skip] instance {r['instance_id']} {r['hyp_slot']}: {type(e).__name__}: {e}")
                    continue
                rec = {
                    "instance_id": int(r["instance_id"]),
                    "hyp_slot": r["hyp_slot"],
                    "is_correct": bool(r["is_correct"]),
                    "model": model_name,
                    **res.to_record(),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    summarize(out)


if __name__ == "__main__":
    main()