"""Embedding backends for Papis AI."""

import os
from abc import ABC, abstractmethod
from typing import List

import numpy as np


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Return a (N, D) numpy array of normalized embeddings."""
        pass

    @property
    @abstractmethod
    def dim(self) -> int:
        pass


class LocalEmbedder(Embedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 8):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        from tqdm import tqdm
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding chunks", leave=False):
            batch = texts[i:i + self.batch_size]
            embs = self.model.encode(
                batch,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
                device="cpu",
            )
            embeddings.append(embs)
        return np.vstack(embeddings).astype(np.float32)


class OpenAIEmbedder(Embedder):
    def __init__(self, model_name: str = "text-embedding-3-small", batch_size: int = 100):
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI embeddings.")
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return dims.get(self.model_name, 1536)

    def embed(self, texts: List[str]) -> np.ndarray:
        from tqdm import tqdm
        embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding chunks (OpenAI)", leave=False):
            batch = texts[i:i + self.batch_size]
            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch,
                encoding_format="float",
            )
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)

        arr = np.array(embeddings, dtype=np.float32)
        # Normalize for cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return arr / norms


def get_embedder(backend: str | None, model_name: str | None) -> Embedder:
    backend = (backend or os.environ.get("PAPIS_AI_EMBEDDING_BACKEND", "local")).lower()

    if backend == "openai":
        model_name = model_name or os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
        return OpenAIEmbedder(model_name)

    if backend == "local":
        model_name = model_name or os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        return LocalEmbedder(model_name)

    raise ValueError(f"Unknown embedding backend: {backend}. Use 'openai' or 'local'.")
