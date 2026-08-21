from __future__ import annotations

import hashlib
import math

# BGE models are trained asymmetrically: queries carry an instruction prefix,
# passages do not. Omitting it measurably degrades retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        query_instruction: str | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        if query_instruction is None:
            query_instruction = BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""
        self.query_instruction = query_instruction

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query, applying the model's query instruction if any."""
        return self.embed([self.query_instruction + query])[0]


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in str(t).lower().split():
                bucket = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
                v[bucket] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]