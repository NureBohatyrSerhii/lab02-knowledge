"""Моделі ембедингів: GeminiEmbedder для роботи й HashEmbedder для тестів без мережі."""

import hashlib
import math
import re
import time
from typing import Protocol

from google import genai
from google.genai import errors, types


class Embedder(Protocol):
    name: str  # записується в метадані колекції Chroma

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _call_with_retry(fn, max_attempts: int = 5):
    delay = 5
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except errors.APIError as exc:
            if exc.code not in (429, 500, 503) or attempt == max_attempts:
                raise
            print(f"  [Embed API {exc.code}] спроба {attempt}/{max_attempts}, чекаю {delay} с...")
            time.sleep(delay)
            delay = min(delay * 2, 40)


class GeminiEmbedder:
    """gemini-embedding-001 із різними task_type для документів і запитів."""

    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768, batch_size: int = 50):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.name = f"{model}:{dim}"
        self.calls = 0
        self._client = genai.Client()  # читає GEMINI_API_KEY із середовища

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            self.calls += 1
            response = _call_with_retry(
                lambda b=batch: self._client.models.embed_content(
                    model=self.model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task,
                        output_dimensionality=self.dim,
                    ),
                )
            )
            vectors.extend(_normalize(list(e.values)) for e in response.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    """Детерміновані ембединги з триграм символів (лише для тестів без API)."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i : i + 3].encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)