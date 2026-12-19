"""Reproducible ranking metrics for explicitly labeled queries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from .retrieval import MAX_QUERY_LENGTH, MODES, Retriever


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    relevant_chunk_ids: frozenset[str]


def load_cases(path: Path | None = None) -> tuple[EvaluationCase, ...]:
    resource = path if path is not None else files("graph_rag").joinpath("data", "evaluation.json")
    with resource.open("rb") as handle:
        raw = handle.read(200_001)
    if len(raw) > 200_000:
        raise ValueError("evaluation file exceeds the 200 KB limit")

    payload = json.loads(raw)
    if not isinstance(payload, list) or not 1 <= len(payload) <= 500:
        raise ValueError("evaluation must contain 1–500 cases")
    cases = []
    for entry in payload:
        if not isinstance(entry, dict):
            raise ValueError("evaluation case must be an object")
        question = entry.get("question")
        identifiers = entry.get("relevant_chunk_ids")
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > MAX_QUERY_LENGTH
            or not isinstance(identifiers, list)
            or not 1 <= len(identifiers) <= 50
            or not all(isinstance(value, str) and 1 <= len(value) <= 75 for value in identifiers)
        ):
            raise ValueError("evaluation case requires a question and 1–50 relevant chunk IDs")
        cases.append(EvaluationCase(question, frozenset(identifiers)))
    return tuple(cases)


def evaluate(
    rankings: tuple[tuple[str, ...], ...],
    cases: tuple[EvaluationCase, ...],
) -> dict[str, float]:
    if not cases:
        raise ValueError("evaluation requires at least one case")
    recalls, reciprocal_ranks = [], []
    for ranking, case in zip(rankings, cases, strict=True):
        ranks = [
            rank for rank, source in enumerate(ranking, 1) if source in case.relevant_chunk_ids
        ]
        recalls.append(len(set(ranking) & case.relevant_chunk_ids) / len(case.relevant_chunk_ids))
        reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
    return {
        "recall": sum(recalls) / len(cases),
        "mrr": sum(reciprocal_ranks) / len(cases),
    }


def rank_cases(
    retriever: Retriever, cases: tuple[EvaluationCase, ...], top_k: int
) -> dict[str, dict[str, float]]:
    unknown_ids = set().union(*(case.relevant_chunk_ids for case in cases)) - retriever.chunk_ids
    if unknown_ids:
        raise ValueError(
            f"evaluation references unknown chunk IDs: {', '.join(sorted(unknown_ids))}"
        )
    return {
        mode: evaluate(
            tuple(
                tuple(
                    hit.chunk.id for hit in retriever.search(case.question, mode=mode, top_k=top_k)
                )
                for case in cases
            ),
            cases,
        )
        for mode in MODES
    }
