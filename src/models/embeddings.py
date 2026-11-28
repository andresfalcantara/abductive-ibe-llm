from __future__ import annotations
from typing import Optional, Sequence, Union
import numpy as np
from sentence_transformers import SentenceTransformer
import warnings
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "infgrad/Jasper-Token-Compression-600M"
DEFAULT_COMPRESSION_RATIO = 0.3333
LENGTH_THRESHOLD = 80 

class Embedder:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        revision: Optional[str] = None,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        compression_ratio: float = DEFAULT_COMPRESSION_RATIO,
        batch_size: int = 64,
        trust_remote_code: bool = True,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.compression_ratio = compression_ratio
        self.batch_size = batch_size
        self.model = self._load(device, dtype, trust_remote_code)

    def _load(self, device: Optional[str], dtype: torch.dtype, trust_remote_code: bool) -> SentenceTransformer:
        last_err: Optional[Exception] = None
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                return SentenceTransformer(
                    self.model_name,
                    revision=self.revision,
                    device=device,
                    trust_remote_code=trust_remote_code,
                    model_kwargs={
                        dtype_key: dtype,
                        "attn_implementation": "sdpa",
                        "trust_remote_code": trust_remote_code,
                    },
                    tokenizer_kwargs={"padding_side": "left"},
                )
            except TypeError as e:
                last_err = e
        raise last_err

    def _warn_if_compressed(self, texts: Sequence[str]) -> None:
        ids = self.model.tokenizer(list(texts), add_special_tokens=True)["input_ids"]
        n_long = sum(1 for x in ids if len(x) > LENGTH_THRESHOLD)
        if n_long:
            warnings.warn(
                f"{n_long} text(s) exceed {LENGTH_THRESHOLD} tokens: token compression "
                f"(compression_ratio={self.compression_ratio}) is active for them.",
                stacklevel=3,
            )

    def embed(self, texts: Union[str, Sequence[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        self._warn_if_compressed(texts)
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            compression_ratio=self.compression_ratio,
        )
        return np.asarray(vecs, dtype=np.float32)

    def cosine(self, a: str, b: str) -> float:
        va, vb = self.embed([a, b])
        return float(np.dot(va, vb))

    def cosine_matrix(self, a_texts: Sequence[str], b_texts: Sequence[str]) -> np.ndarray:
        return self.embed(a_texts) @ self.embed(b_texts).T