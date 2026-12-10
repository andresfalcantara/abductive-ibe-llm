from __future__ import annotations

import argparse

from src.config import PROJECT_ROOT
from src.models.embeddings import DEFAULT_COMPRESSION_RATIO, DEFAULT_EMBEDDING_MODEL, Embedder
from src.models.llm import LLM
from src.models.nli import DEFAULT_NLI_MODEL, NLI


def load_locked() -> dict:
    path = PROJECT_ROOT / "configs" / "locked_config.yaml"
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def test_nli(model_name: str, revision: str | None) -> None:
    print(f"[NLI] {model_name} (revision={revision})")
    nli = NLI(model_name, revision=revision)
    print(f"  id2label     : {nli.id2label}")
    print(f"  entail_idx   : {nli.entail_idx}")
    assert nli.entail_idx == 0, "model card says entailment = 0; check id2label above"

    entail = nli.p_entail(
        "The glass fell off the counter and shattered on the tile.",
        "The glass broke when it hit the floor.",
    )
    contra = nli.p_entail(
        "Every seat on the flight was taken.",
        "There were several empty seats on the plane.",
    )
    print(f"  entailment pair    : {entail:.3f}")
    print(f"  contradiction pair : {contra:.3f}")
    assert entail > 0.8, "obvious entailment should score high"
    assert contra < 0.2, "obvious contradiction should score low"

    fwd = nli.p_entail("A man is playing a guitar on stage.", "A man is playing an instrument.")
    rev = nli.p_entail("A man is playing an instrument.", "A man is playing a guitar on stage.")
    print(f"  specific->general  : {fwd:.3f}   general->specific: {rev:.3f}")
    assert fwd > rev, "entailment should be directional"

    batch = nli.p_entail_batch([("a dog runs", "an animal moves")] * 3)
    assert len(batch) == 3 and all(0.0 <= x <= 1.0 for x in batch)
    print("  OK")


def test_embeddings(model_name: str, revision: str | None, compression_ratio: float) -> None:
    print(f"[Embedder] {model_name} (revision={revision}, compression_ratio={compression_ratio})")
    emb = Embedder(model_name, revision=revision, compression_ratio=compression_ratio)
    print(f"  default_prompt_name: {getattr(emb.model, 'default_prompt_name', None)}")
    print(f"  prompts            : {getattr(emb.model, 'prompts', None)}")

    para = emb.cosine("Zoe slipped on the stairs.", "Zoe fell down the steps.")
    unrel = emb.cosine("Zoe slipped on the stairs.", "The stock market closed higher today.")
    print(f"  paraphrase cosine : {para:.3f}")
    print(f"  unrelated cosine  : {unrel:.3f}")
    assert para > unrel, "paraphrases must be closer than unrelated sentences"

    ab = emb.cosine("short noun phrase", "another phrase")
    ba = emb.cosine("another phrase", "short noun phrase")
    assert abs(ab - ba) < 1e-4, "cosine must be symmetric"

    vecs = emb.embed(["a", "b", "c"])
    assert vecs.shape[0] == 3
    norms = (vecs ** 2).sum(axis=1) ** 0.5
    assert all(abs(n - 1.0) < 1e-3 for n in norms), "embeddings must be L2-normalised"

    m = emb.cosine_matrix(["slipped on the stairs", "heavy rain"], ["Zoe fell down the steps.", "It rained."])
    assert m.shape == (2, 2)
    print(f"  node x observation matrix:\n{m}")
    print("  OK")


def test_llm(model_name: str) -> None:
    print(f"[LLM] {model_name} (device handled automatically)")
    llm = LLM(model_name)

    context = "Zoe left home at 7am.\n"
    fluent = "Zoe slipped on the stairs while leaving."
    shuffled = "stairs the slipped on while Zoe leaving."
    lp_fluent = llm.mean_logprob(context, fluent)
    lp_shuf = llm.mean_logprob(context, shuffled)
    print(f"  mean logprob fluent   : {lp_fluent:.3f}")
    print(f"  mean logprob shuffled : {lp_shuf:.3f}")
    assert lp_fluent > lp_shuf, "fluent text should have higher per-token logprob"

    lps = llm.token_logprobs(context, fluent)
    assert len(lps) > 0 and all(x <= 0 for x in lps), "logprobs must be <= 0"

    try:
        llm.token_logprobs("foo", "bar")
        print("  (no straddle on this tokenizer for 'foo'+'bar' -- fine, guard just did not trigger)")
    except ValueError:
        print("  boundary guard triggered correctly")

    prompt = 'Reply with exactly this JSON and nothing else: {"ok": true}'
    a = llm.generate(prompt, temperature=0.0, max_new_tokens=20)
    b = llm.generate(prompt, temperature=0.0, max_new_tokens=20)
    print(f"  generate -> {a!r}")
    assert a and a == b, "greedy generation must be non-empty and deterministic"
    print("  OK")


def main() -> None:
    cfg = load_locked()
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--nli", default=cfg.get("nli_model", DEFAULT_NLI_MODEL))
    ap.add_argument("--nli-revision", default=cfg.get("nli_revision"))
    ap.add_argument("--embedder", default=cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
    ap.add_argument("--embedder-revision", default=cfg.get("embedding_revision"))
    ap.add_argument(
        "--compression-ratio",
        type=float,
        default=cfg.get("embedding_compression_ratio", DEFAULT_COMPRESSION_RATIO),
    )
    ap.add_argument("--only", nargs="*", choices=["nli", "embeddings", "llm"])
    args = ap.parse_args()

    run = set(args.only) if args.only else {"nli", "embeddings", "llm"}
    if "nli" in run:
        test_nli(args.nli, args.nli_revision)
    if "embeddings" in run:
        test_embeddings(args.embedder, args.embedder_revision, args.compression_ratio)
    if "llm" in run:
        test_llm(args.llm)
    print("\nAll selected smoke tests passed.")


if __name__ == "__main__":
    main()