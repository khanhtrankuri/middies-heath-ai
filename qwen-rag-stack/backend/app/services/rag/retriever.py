from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence

from .config import RetrievedChunk
from .embeddings import EmbeddingProvider
from .reranker import Reranker
from .sparse import BM25Retriever
from .vector_store import FAISSVectorStore


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]], *, top_k: int, rank_constant: int = 60
) -> list[RetrievedChunk]:
    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] += 1.0 / (rank_constant + rank)
            chunks[chunk.chunk_id] = chunk
    fused = [chunk.model_copy(update={"score": scores[chunk_id]}) for chunk_id, chunk in chunks.items()]
    return sorted(fused, key=lambda item: (-item.score, item.chunk_id))[:top_k]


# Each source-checked card carries a developer-written Vietnamese topic line, e.g.
# "Nhãn chủ đề tiếng Việt (...): sốt xuất huyết Dengue." It is not part of the source text.
_TOPIC_LINE = re.compile(r"Nhãn chủ đề tiếng Việt[^:\n]*:\s*([^\n]+)")
# Worth one top rank in a single RRF list (1/61), so a named topic can overtake a generic card
# without outranking a chunk that both retrievers already agree on.
TOPIC_BONUS = 1.0 / 61


def _fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return " ".join("".join(c for c in normalized if unicodedata.category(c) != "Mn").split())


def topic_labels(chunks: Sequence) -> dict[str, list[str]]:
    """source_id -> folded Vietnamese topic labels of at least 3 characters."""
    labels: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        match = _TOPIC_LINE.search(chunk.text)
        if not match or not chunk.metadata.source_id:
            continue
        for label in re.split(r"[,;/()]", match.group(1)):
            folded = _fold(label).strip(" .")
            if len(folded) >= 3 and folded not in labels[chunk.metadata.source_id]:
                labels[chunk.metadata.source_id].append(folded)
    return dict(labels)


def _named_span(label: str, folded_question: str) -> int:
    """Characters of the longest run of label words named in the question, or 0.

    A partial run must be at least two words: "sốt xuất huyết Dengue" is named by
    "sốt xuất huyết", but a one-word fragment like "viêm" names nothing.
    """
    words = label.split()
    for size in range(len(words), 0, -1):
        if size < len(words) and size < 2:
            break
        for start in range(len(words) - size + 1):
            phrase = " ".join(words[start:start + size])
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", folded_question):
                return len(phrase)
    return 0


def boost_named_topic(
    question: str, chunks: Sequence[RetrievedChunk], labels: dict[str, list[str]]
) -> list[RetrievedChunk]:
    """Boost the card whose topic label is the longest phrase named in the question.

    "sốt xuất huyết có dấu hiệu nào" names both "sốt" (fever card) and "sốt xuất huyết"
    (dengue card); only the longest match is boosted.
    """
    folded = _fold(question)
    best, winners = 0, set()
    for source_id, names in labels.items():
        for name in names:
            matched = _named_span(name, folded)
            if matched > best:
                best, winners = matched, {source_id}
            elif matched and matched == best:
                winners.add(source_id)
    if not winners:
        return list(chunks)
    boosted = [
        chunk.model_copy(update={"score": chunk.score + TOPIC_BONUS}) if chunk.metadata.source_id in winners else chunk
        for chunk in chunks
    ]
    return sorted(boosted, key=lambda item: (-item.score, item.chunk_id))


class Retriever:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: FAISSVectorStore,
        reranker: Reranker,
        sparse_retriever: BM25Retriever | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.reranker = reranker
        chunks = getattr(vector_store, "chunks", [])
        self.sparse_retriever = sparse_retriever or BM25Retriever(chunks)
        self.topic_labels = topic_labels(chunks)

    def retrieve(
        self,
        queries: Sequence[str],
        *,
        candidate_k: int | None = None,
        final_k: int,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        fusion_top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        normalized_queries = [query.strip() for query in queries if query.strip()]
        if not normalized_queries:
            return []
        dense_k = dense_top_k or candidate_k or 30
        sparse_k = sparse_top_k or candidate_k or 30
        fusion_k = fusion_top_k or candidate_k or 20
        query_vectors = self.embedding_provider.embed_queries(normalized_queries)
        rankings: list[list[RetrievedChunk]] = []
        for row, query in enumerate(normalized_queries):
            rankings.append(self.vector_store.search(query_vectors[row : row + 1], dense_k))
            sparse = self.sparse_retriever.search(query, sparse_k)
            if sparse:
                rankings.append(sparse)
        fused = reciprocal_rank_fusion(rankings, top_k=fusion_k)
        # The first query is the user's own question; later ones add patient context.
        fused = boost_named_topic(normalized_queries[0], fused, self.topic_labels)
        # Follow-up messages may only say "2 days"; include patient context in reranking.
        return self.reranker.rerank("\n".join(normalized_queries), fused, final_k)
