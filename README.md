# Graph RAG Knowledge Assistant

Search a fictional engineering operations handbook with sparse vectors and a NetworkX entity graph. Inspect the retrieval path and trace every answer excerpt back to a source chunk. The included assistant and examples run offline without API keys.

## Run it

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required.

```sh
uv sync --locked
uv run graph-rag ask 'Which team owns Orion API and how should I page them?'
uv run graph-rag ask 'Orion API recovery' --mode graph --json
uv run graph-rag graph
uv run graph-rag evaluate --top-k 3
```

The first query retrieves ownership and paging instructions from separate source documents. JSON results include each citation, component rank, and entity path. Graph edges are co-occurrences and carry their supporting chunk IDs.

## Retrieval

1. Split documents on paragraph boundaries and cap chunk lengths.
2. Resolve case-insensitive, token-bounded names and aliases with a longest-match extractor.
3. Fit sparse TF-IDF vectors and build an inverted index for cosine search. Build a NetworkX graph with an edge for each pair of entities mentioned in the same chunk.
4. Search for directly mentioned entities and one-hop neighbors. Give direct matches more weight and discount frequently mentioned neighbors. Use reciprocal-rank fusion in hybrid mode so raw vector and graph score scales can differ.
5. Pass source excerpts to the deterministic evidence selector. An adapter can implement the selector protocol with a model and return candidate indices. The assistant validates those indices and constructs output from original excerpts.

Custom corpus JSON follows [the demo schema](src/graph_rag/data/corpus.json). Use `--corpus file.json` before the command. Use individually labeled `--cases file.json` with `evaluate` when evaluating a custom corpus. Chunk IDs are the document ID and a 1-based paragraph/window index joined by a colon.

## Evaluation

The CLI reports macro recall and mean reciprocal rank at the selected cutoff for vector, graph, and hybrid over seven hand-labeled fictional questions. Corpus and labels ship together so you can reproduce the comparison. The tiny fixture illustrates behavior and trade-offs. It cannot estimate production retrieval quality.

## Checks

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked bandit -r src
```

## Scope

The entity catalog is curated. Aliases missing from the catalog and paraphrases with little vocabulary overlap can be missed. Graph edges represent co-mentions and can introduce irrelevant related documents. The selector uses token overlap and can return tangential excerpts. The in-memory index is rebuilt on each CLI invocation, with bounded corpus, chunk, and query sizes. The system is intended for local trusted corpora. A multi-user version would need authorization before retrieval and citation delivery.

[Interview notes](docs/INTERVIEW.md)

See the [local verification report](docs/verification.md) for the recorded checks.
