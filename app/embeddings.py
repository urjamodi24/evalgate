"""Local, free embeddings.

Design decision: Chroma ships an ONNX build of all-MiniLM-L6-v2 (384-dim). Wrapping it for
LangChain gives us embeddings with no API key, no GPU, no PyTorch, and no per-token cost, so
the retrieval half of the pipeline is identical on a laptop, in CI and in the container.
The trade-off is quality: a hosted embedding model would retrieve better on hard queries.
Because it sits behind LangChain's Embeddings interface, swapping it is a one-line change.
"""
from __future__ import annotations

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings


class LocalMiniLMEmbeddings(Embeddings):
    def __init__(self) -> None:
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
