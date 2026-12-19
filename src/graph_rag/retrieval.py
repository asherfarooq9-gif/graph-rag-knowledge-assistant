"""Sparse cosine, entity graph expansion and reciprocal-rank fusion."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import log, sqrt
from typing import Literal

import networkx as nx

from .corpus import Chunk, Corpus, EntityExtractor, chunk_documents, terms

Mode = Literal["vector", "graph", "hybrid"]
MODES: tuple[Mode, ...] = ("vector", "graph", "hybrid")
MAX_QUERY_LENGTH = 1_000
RRF_K = 20
MAX_NEIGHBORS = 12
MAX_ENTITIES_PER_CHUNK = 40
MAX_QUERY_ENTITIES = 24


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    vector_rank: int | None
    graph_rank: int | None
    graph_paths: tuple[tuple[str, ...], ...]


class SparseIndex:
    """Fit smoothed TF-IDF and use an inverted index for sparse cosine scores."""

    def __init__(self, chunks: tuple[Chunk, ...]) -> None:
        term_counts = {chunk.id: Counter(terms(chunk.text)) for chunk in chunks}
        frequency = Counter(term for counts in term_counts.values() for term in counts)
        self._idf = {
            term: 1 + log((1 + len(chunks)) / (1 + count)) for term, count in frequency.items()
        }
        self._postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for chunk_id, counts in term_counts.items():
            for term, weight in self._vector(counts).items():
                self._postings[term].append((chunk_id, weight))

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        weights = {
            term: (1 + log(count)) * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }
        norm = sqrt(sum(weight**2 for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()}

    def search(self, question: str) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        for term, weight in self._vector(Counter(terms(question))).items():
            for chunk_id, chunk_weight in self._postings[term]:
                scores[chunk_id] += weight * chunk_weight
        return dict(scores)


class EntityGraph:
    """An undirected co-occurrence graph with source chunk IDs on each edge."""

    def __init__(self, chunks: tuple[Chunk, ...], extractor: EntityExtractor) -> None:
        self._extract = extractor.extract
        self._graph = nx.Graph()
        self._mentions: dict[str, list[str]] = defaultdict(list)
        for chunk in chunks:
            entities = sorted(self._extract(chunk.text))
            if len(entities) > MAX_ENTITIES_PER_CHUNK:
                raise ValueError(
                    f"{chunk.id} exceeds the {MAX_ENTITIES_PER_CHUNK}-entity limit per chunk"
                )
            for entity in entities:
                self._graph.add_node(entity)
                self._mentions[entity].append(chunk.id)
            for left, right in combinations(entities, 2):
                if not self._graph.has_edge(left, right):
                    self._graph.add_edge(left, right, chunks=[])
                self._graph[left][right]["chunks"].append(chunk.id)

    @property
    def relationships(self) -> dict[tuple[str, str], tuple[str, ...]]:
        return {
            tuple(sorted((left, right))): tuple(data["chunks"])
            for left, right, data in self._graph.edges(data=True)
        }

    def search(
        self, question: str
    ) -> tuple[dict[str, float], dict[str, tuple[tuple[str, ...], ...]]]:
        scores: dict[str, float] = defaultdict(float)
        paths: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        seeds = self._extract(question)
        if len(seeds) > MAX_QUERY_ENTITIES:
            raise ValueError(f"question exceeds the {MAX_QUERY_ENTITIES}-entity graph lookup limit")
        for seed in seeds:
            if seed not in self._graph:
                continue
            for source in self._mentions[seed]:
                scores[source] += 1.0
                paths[source].add((seed,))
            neighbors = sorted(
                self._graph[seed],
                key=lambda neighbor: (-len(self._graph[seed][neighbor]["chunks"]), neighbor),
            )
            for neighbor in neighbors[:MAX_NEIGHBORS]:
                weight = 0.55 / sqrt(len(self._mentions[neighbor]))
                for source in self._mentions[neighbor]:
                    paths[source].add((seed, neighbor))
                    scores[source] += weight
        return dict(scores), {source: tuple(sorted(value)) for source, value in paths.items()}


def _rank(scores: dict[str, float]) -> dict[str, int]:
    order = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))
    return {identifier: rank for rank, identifier in enumerate(order, 1)}


class Retriever:
    def __init__(self, corpus: Corpus) -> None:
        chunks = chunk_documents(corpus.documents)
        self._chunks = {chunk.id: chunk for chunk in chunks}
        self.vector = SparseIndex(chunks)
        self.graph = EntityGraph(chunks, EntityExtractor(corpus.aliases))

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(self._chunks)

    def search(self, question: str, *, mode: Mode = "hybrid", top_k: int = 5) -> tuple[Hit, ...]:
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > MAX_QUERY_LENGTH
        ):
            raise ValueError(f"question must contain 1–{MAX_QUERY_LENGTH} characters")
        if mode not in MODES:
            raise ValueError(f"unsupported mode: {mode}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer from 1 to 20")

        vector_scores = self.vector.search(question) if mode != "graph" else {}
        graph_scores, paths = self.graph.search(question) if mode != "vector" else ({}, {})
        vector_ranks, graph_ranks = _rank(vector_scores), _rank(graph_scores)
        if mode == "hybrid":
            scores = {
                source: sum(
                    1 / (RRF_K + ranks[source])
                    for ranks in (vector_ranks, graph_ranks)
                    if source in ranks
                )
                for source in vector_ranks.keys() | graph_ranks.keys()
            }
        else:
            scores = vector_scores if mode == "vector" else graph_scores
        return tuple(
            Hit(
                self._chunks[source],
                scores[source],
                vector_ranks.get(source),
                graph_ranks.get(source),
                paths.get(source, ()),
            )
            for source in list(_rank(scores))[:top_k]
        )
