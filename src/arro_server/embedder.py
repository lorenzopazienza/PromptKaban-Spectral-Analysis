# MODIFIED FILE
# Original source: Genefold/arro-server (https://github.com/Genefold/arro-server)
# Copyright 2026 GENEFOLD AI LTD — Apache License 2.0
# Modified for the PromptKaban group project (LUISS):
#   - Added EmbedderService singleton wrapping nomic-embed-text-v1.5
#   - Added lazy-load pattern with SentenceTransformer trust_remote_code
#   - Added task-prefix injection required by the Nomic v1.5 model
#   - Added Matryoshka dimension truncation and re-normalization to match query demo
# See CHANGES.md for full modification record.
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

_TASK_PREFIX = "search_query: "


class EmbedderService:
    """Singleton that wraps a SentenceTransformer model for query embedding.

    Only loaded when the [nlp] extra is installed.  The engine falls back
    gracefully to vector-only search when this service is absent.
    """

    _instance: EmbedderService | None = None

    def __init__(self, model_name: str, emb_dim: int = 256) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for natural-language search. "
                "Install it with: pip install 'arro-server[nlp]'"
            ) from exc

        log.info("Loading embedder model: %s", model_name)
        self.model_name = model_name
        self.emb_dim = emb_dim
        self._model     = SentenceTransformer(
            model_name,
            trust_remote_code=True,
        )
        EmbedderService._instance = self
        log.info(f"Embedder model loaded. Matryoshka dimension set to {self.emb_dim}.")

    @classmethod
    def get(cls) -> EmbedderService:
        if cls._instance is None:
            from .settings import get_settings
            settings = get_settings()
            
            # Fetch the dimension we set in the Dockerfile (defaults to 256)
            emb_dim = int(os.environ.get("ARRO_SERVER_EMB_DIM", "256"))
            cls._instance = cls(settings.embedder_model, emb_dim)
        return cls._instance

    def embed(self, text: str) -> np.ndarray:
        """Return a float64 unit-normalised embedding for *text*."""
        prefixed = _TASK_PREFIX + text
        
        # 1. Encode at full 768d without normalizing
        vec = self._model.encode(
            prefixed,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        
        # 2. Matryoshka Truncation (slice to dim)
        vec = vec[:self.emb_dim]
        
        # 3. Standard Matryoshka practice: re-normalise after slicing
        # This matches the logic in generate_query_embeddings.py exactly
        norm = np.linalg.norm(vec)
        vec = vec / (norm + 1e-12)
        
        return np.asarray(vec, dtype=np.float64)