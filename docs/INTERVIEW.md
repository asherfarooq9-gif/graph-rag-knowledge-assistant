# Interview notes

## Suggested demonstration

Ask the assistant who owns Orion API and how to page that team. Inspect JSON to see which evidence each search ranked and how the Platform Reliability entity connected the ownership and paging records. Then run `graph-rag evaluate --top-k 3` and explain which search mode produced the best metric on this particular fixture.

## Design decisions

- **Why NetworkX?** The collection fits in memory, so it is easy to iterate on graph construction and inspect edge provenance. A shared graph or continuously updated corpus would benefit from a durable graph store.
- **Why sparse vectors?** TF-IDF is deterministic, small, and easy to audit. It captures token overlap. Dense embeddings can improve paraphrase retrieval at the cost of model operations and evaluation complexity.
- **Why fuse ranks?** Cosine similarity and graph scores have different meanings. Reciprocal-rank fusion combines the ranked lists without calibrating score scales.
- **How did you constrain model output?** The selector boundary only accepts candidate indices. Source text and citation IDs are assembled locally. Index validation enforces attribution while relevance still depends on retrieval and selection quality.
- **What happens with ambiguous or common entities?** Ambiguous aliases are rejected at load time. Graph traversal limits the neighbor list and discounts entities appearing in more chunks. An ambiguous reference in a question can still select the wrong relation, especially when co-occurrence edges are weak.
- **How would you evaluate more rigorously?** Build independent query sets with adjudicated source labels. Include paraphrases, bridge queries, abstentions, and query types with zero entity matches. Track retrieval recall, MRR, citation relevance, answer coverage, and latency across document collections.

## CV phrasing

Built a citation-first Graph RAG prototype using NetworkX, sparse vector search, and rank fusion. Added offline retrieval evaluation and deterministic, source-constrained answer selection.
