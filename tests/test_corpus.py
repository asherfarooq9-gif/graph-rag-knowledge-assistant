import json

import pytest

from graph_rag.corpus import CHUNK_SIZE, Document, EntityExtractor, chunk_documents, load_corpus


def test_entity_extraction_uses_longest_match_and_token_boundaries():
    source = load_corpus()
    aliases = source.aliases | {("platform",): "Platform"}
    extractor = EntityExtractor(aliases)

    assert extractor.extract("The ORION API and SRE consult Platform Reliability.") == (
        "Orion API",
        "Platform Reliability",
    )
    assert extractor.extract("Orionite has no recognized entity") == ()


def test_chunk_ids_and_text_are_stable():
    document = Document("runbook", "Runbook", "intro\n\n" + "x" * (CHUNK_SIZE + 5))
    chunks = chunk_documents((document,))

    assert [chunk.id for chunk in chunks] == ["runbook:1", "runbook:2", "runbook:3"]
    assert chunks[0].text == "intro"
    assert chunks[1].text + chunks[2].text == "x" * (CHUNK_SIZE + 5)


@pytest.mark.parametrize(
    ("documents", "entities", "error"),
    [
        ([{"id": "source", "title": "One", "text": "Text"}] * 2, {}, "duplicate"),
        (
            [{"id": "source", "title": "One", "text": "Text"}],
            {"One": ["alias"], "Two": ["ALIAS"]},
            "ambiguous",
        ),
        ([], {}, "1–200 documents"),
    ],
)
def test_invalid_corpus_rejected(tmp_path, documents, entities, error):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({"documents": documents, "entities": entities}))

    with pytest.raises(ValueError, match=error):
        load_corpus(path)
