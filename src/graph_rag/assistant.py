"""Provide attributed excerpts from retrieved evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .corpus import terms
from .retrieval import Hit, Mode, Retriever

SENTENCES = re.compile(r"(?<=[.!?])\s+")
MAX_EXCERPTS = 3


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    document_id: str
    title: str
    quote: str


@dataclass(frozen=True)
class Answer:
    text: str
    citations: tuple[Citation, ...]
    retrieval: tuple[Hit, ...]


class EvidenceSelector(Protocol):
    """An adapter may select citations from the allowed candidates by index."""

    def select(self, question: str, candidates: tuple[Citation, ...]) -> tuple[int, ...]: ...


class OfflineSelector:
    """Deterministic stand-in for an LLM reranker, with no network calls."""

    def select(self, question: str, candidates: tuple[Citation, ...]) -> tuple[int, ...]:
        remaining_words = set(terms(question))
        candidate_words = [set(terms(candidate.quote)) for candidate in candidates]
        remaining_indices = set(range(len(candidates)))
        selected = []
        while remaining_indices and len(selected) < MAX_EXCERPTS:
            index = max(
                remaining_indices,
                key=lambda item: (len(remaining_words & candidate_words[item]), -item),
            )
            new_words = remaining_words & candidate_words[index]
            if not new_words:
                break
            selected.append(index)
            remaining_words -= new_words
            chunk_id = candidates[index].chunk_id
            remaining_indices = {
                item for item in remaining_indices if candidates[item].chunk_id != chunk_id
            }
        return tuple(selected)


class KnowledgeAssistant:
    def __init__(self, retriever: Retriever, selector: EvidenceSelector | None = None) -> None:
        self._retriever = retriever
        self._selector = selector if selector is not None else OfflineSelector()

    def ask(self, question: str, *, mode: Mode = "hybrid", top_k: int = 5) -> Answer:
        hits = self._retriever.search(question, mode=mode, top_k=top_k)
        candidates = tuple(
            Citation(hit.chunk.id, hit.chunk.document_id, hit.chunk.title, quote)
            for hit in hits
            for quote in SENTENCES.split(hit.chunk.text)
            if quote.strip()
        )
        if not candidates:
            return Answer("I found no relevant evidence in the indexed documents.", (), hits)

        indices = self._selector.select(question, candidates)
        if any(type(index) is not int or not 0 <= index < len(candidates) for index in indices):
            raise ValueError("evidence selector returned an invalid citation index")
        citations = tuple(candidates[index] for index in dict.fromkeys(indices[:MAX_EXCERPTS]))
        if not citations:
            return Answer("I found no relevant evidence in the indexed documents.", (), hits)
        text = "\n".join(f"{citation.quote} [{citation.chunk_id}]" for citation in citations)
        return Answer(text, citations, hits)
