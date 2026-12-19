import json

import pytest

from graph_rag.cli import main
from graph_rag.corpus import load_corpus
from graph_rag.evaluation import EvaluationCase, evaluate, rank_cases
from graph_rag.retrieval import Retriever


def test_recall_and_mrr_are_macro_averaged():
    cases = (
        EvaluationCase("first", frozenset({"a", "b"})),
        EvaluationCase("second", frozenset({"c"})),
        EvaluationCase("third", frozenset({"d"})),
    )
    metrics = evaluate((("z", "a"), ("c",), ("z",)), cases)

    assert metrics == {"recall": 0.5, "mrr": 0.5}


def test_evaluation_rejects_fixture_label_typos():
    retriever = Retriever(load_corpus())
    cases = (EvaluationCase("Orion API", frozenset({"unknown:1"})),)

    with pytest.raises(ValueError, match="unknown chunk IDs: unknown:1"):
        rank_cases(retriever, cases, 3)


def test_cli_uses_packaged_corpus_and_cases(capsys):
    main(["ask", "Who owns Orion API?", "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert answer["citations"][0]["chunk_id"] == "orion-ownership:1"

    main(["evaluate", "--top-k", "3"])
    result = json.loads(capsys.readouterr().out)
    assert result["cases"] == 7
    assert result["top_k"] == 3
    assert set(result["metrics"]) == {"vector", "graph", "hybrid"}
