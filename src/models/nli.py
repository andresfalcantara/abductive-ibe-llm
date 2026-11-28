from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
from sentence_transformers import CrossEncoder

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_NLI_MODEL = "dleemiller/finecat-nli-dbv3-l"

class NLI:
    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None,
        revision: Optional[str] = None,
        batch_size: int = 32,
        entail_idx: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.revision = revision
        self.batch_size = batch_size

        self.model = CrossEncoder(model_name, revision=revision, device=device)

        self.id2label = {int(i): str(l) for i, l in self.model.model.config.id2label.items()}
        if entail_idx is not None:
            self.entail_idx = int(entail_idx)
        else:
            idx = [i for i, lab in self.id2label.items() if lab.lower().startswith("entail")]
            if len(idx) != 1:
                raise ValueError(
                    f"Could not identify a unique entailment label in {self.id2label}. "
                    "Pass entail_idx explicitly (model card: entailment = 0)."
                )
            self.entail_idx = idx[0]

    def p_entail_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        probs = np.asarray(
            self.model.predict(
                [(p, h) for p, h in pairs],
                batch_size=self.batch_size,
                apply_softmax=True,
                show_progress_bar=False,
            )
        )
        if probs.ndim == 1:
            probs = probs[None, :]
        return probs[:, self.entail_idx].astype(float).tolist()

    def p_entail(self, premise: str, hypothesis: str) -> float:
        return self.p_entail_batch([(premise, hypothesis)])[0]