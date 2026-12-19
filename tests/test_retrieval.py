import pytest

from graph_rag.assistant import KnowledgeAssistant
from graph_rag.corpus import Corpus, Document, load_corpus
from graph_rag.retrieval import Retriever


def test_graph_recovers_a_bridge_without_query_token_overlap():
    corpus = Corpus(
        documents=(
            Document("entry", "Ownership", "Orion API uses Atlas DB."),
            Document("target", "Restoration handbook", "Atlas DB verifies backup manifests."),
            Document("noise", "Release", "Northstar releases ship weekly."),
        ),
        aliases={("orion", "api"): "Orion API", ("atlas", "db"): "Atlas DB"},
    )
    retriever = Retriever(corpus)
    vector = retriever.search("Orion API", mode="vector")
    hybrid = retriever.search("Orion API")

    assert [hit.chunk.id for hit in vector] == ["entry:1"]
    assert [hit.chunk.id for hit in hybrid] == ["entry:1", "target:1"]
    assert hybrid[1].vector_rank is None
    assert hybrid[1].graph_paths == (("Orion API", "Atlas DB"),)
    assert retriever.graph.relationships == {("Atlas DB", "Orion API"): ("entry:1",)}


def test_assistant_returns_grounded_excerpts_across_documents():
    assistant = KnowledgeAssistant(Retriever(load_corpus()))
    answer = assistant.ask("Which team owns Orion API and how should I page them?")
    chunks = {hit.chunk.id: hit.chunk.text for hit in answer.retrieval}

    assert [citation.chunk_id for citation in answer.citations] == ["orion-ownership:1", "paging:1"]
    assert all(citation.quote in chunks[citation.chunk_id] for citation in answer.citations)
    assert "[orion-ownership:1]" in answer.text
    assert "[paging:1]" in answer.text


def test_assistant_abstains_without_evidence():
    assistant = KnowledgeAssistant(Retriever(load_corpus()))

    answer = assistant.ask("zebra polynomials")
    assert answer.citations == ()
    assert answer.retrieval == ()
    assert "no relevant evidence" in answer.text


class IncorrectSelector:
    def select(self, question, candidates):
        return (len(candidates),)


def test_assistant_rejects_invalid_citation_selector_output():
    assistant = KnowledgeAssistant(Retriever(load_corpus()), IncorrectSelector())

    with pytest.raises(ValueError, match="citation index"):
        assistant.ask("Orion API")


@pytest.mark.parametrize("top_k", [0, -1, 21, True, 1.5])
def test_retrieval_rejects_invalid_cutoffs(top_k):
    retriever = Retriever(load_corpus())

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("Orion API", top_k=top_k)


def test_graph_limits_dense_cooccurrence_chunks():
    from graph_rag.retrieval import MAX_ENTITIES_PER_CHUNK

    terms = [f"term{i}" for i in range(MAX_ENTITIES_PER_CHUNK + 1)]
    corpus = Corpus(
        documents=(Document("dense", "Dense document", " ".join(terms)),),
        aliases={(term,): term for term in terms},
    )

    with pytest.raises(ValueError, match="entity limit per chunk"):
        Retriever(corpus)
