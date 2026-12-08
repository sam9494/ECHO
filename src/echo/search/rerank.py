"""Re-ranking retrieved passages (DECISIONS.md P1-24).

A reranker reads the question and a passage together and scores how well the passage answers it: slower than
comparing precomputed vectors, so it only re-orders the fused top candidates. bge-reranker-v2-m3 runs locally with
sentence-transformers (the optional `embed` extra). Tests use a fake reranker.
"""

from __future__ import annotations

import threading
from typing import Protocol


class Reranker(Protocol):
    name: str  # e.g. "bge-reranker-v2-m3"

    def score(self, question: str, texts: list[str]) -> list[float]:
        """One relevance score per text; higher is more relevant."""
        ...


class BgeReranker:
    name = "bge-reranker-v2-m3"
    model_id = "BAAI/bge-reranker-v2-m3"

    def __init__(self, max_length: int = 512, batch_size: int = 32) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("the reranker needs the embed extra: uv sync --extra embed") from e
        device = "mps" if torch.backends.mps.is_available() else "cpu"  # CPU is ~3x slower (DEBT D-035)
        self.model = CrossEncoder(self.model_id, device=device, max_length=max_length)
        self.batch_size = batch_size
        self._lock = threading.Lock()  # eval questions run in threads; one model, one caller at a time

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            scores = self.model.predict([(question, t) for t in texts], batch_size=self.batch_size,
                                        show_progress_bar=False)
        return [float(s) for s in scores]

    def version(self) -> str:
        """Model id @ the Hugging Face revision the weights came from."""
        from huggingface_hub import snapshot_download

        path = snapshot_download(self.model_id, local_files_only=True)
        return f"{self.model_id}@{path.rstrip('/').rsplit('/', 1)[-1][:12]}"


RERANKERS = {"bge-reranker-v2-m3": BgeReranker}


def get(name: str) -> Reranker:
    if name not in RERANKERS:
        raise KeyError(f"unknown reranker {name!r}; known: {', '.join(RERANKERS)}")
    return RERANKERS[name]()


def version(reranker: Reranker) -> str:
    return reranker.version() if hasattr(reranker, "version") else reranker.name
