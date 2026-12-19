"""Validated corpus input, tokenization and entity resolution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

MAX_CORPUS_BYTES = 2_000_000
MAX_DOCUMENTS = 200
MAX_ENTITIES = 500
MAX_CHUNKS = 2_000
CHUNK_SIZE = 850
WORD = re.compile(r"[^\W_]+", re.UNICODE)
DOCUMENT_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
    ]
)


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    aliases: dict[tuple[str, ...], str]


def tokens(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def terms(text: str) -> list[str]:
    return [word for word in tokens(text) if word not in STOP_WORDS]


def _string(value: Any, name: str, length: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > length:
        raise ValueError(f"{name} must contain 1–{length} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} contains an invalid Unicode character") from error
    return value.strip()


def load_corpus(path: Path | None = None) -> Corpus:
    """Load a bounded JSON file, or the packaged fictional operations handbook."""
    resource = path if path is not None else files("graph_rag").joinpath("data", "corpus.json")
    with resource.open("rb") as handle:
        raw = handle.read(MAX_CORPUS_BYTES + 1)
    if len(raw) > MAX_CORPUS_BYTES:
        raise ValueError("corpus exceeds the 2 MB limit")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("corpus must be a JSON object")
    documents = payload.get("documents")
    entities = payload.get("entities")
    if not isinstance(documents, list) or not 1 <= len(documents) <= MAX_DOCUMENTS:
        raise ValueError(f"corpus must contain 1–{MAX_DOCUMENTS} documents")
    if not isinstance(entities, dict) or len(entities) > MAX_ENTITIES:
        raise ValueError(f"entities must be an object with up to {MAX_ENTITIES} entries")

    parsed_documents = []
    document_ids = set()
    for entry in documents:
        if not isinstance(entry, dict):
            raise ValueError("each document must be an object")
        doc_id = _string(entry.get("id"), "document ID", 64)
        if DOCUMENT_ID.fullmatch(doc_id) is None or doc_id in document_ids:
            raise ValueError(f"invalid or duplicate document ID: {doc_id}")
        document_ids.add(doc_id)
        parsed_documents.append(
            Document(
                doc_id,
                _string(entry.get("title"), "document title", 150),
                _string(entry.get("text"), "document text", 20_000),
            )
        )

    alias_map: dict[tuple[str, ...], str] = {}
    for entity, aliases in entities.items():
        entity = _string(entity, "entity name", 80)
        if not isinstance(aliases, list) or len(aliases) > 20:
            raise ValueError(f"aliases for {entity} must be a list with up to 20 entries")
        for alias in [entity, *aliases]:
            alias_tokens = tuple(tokens(_string(alias, "entity alias", 80)))
            if not 1 <= len(alias_tokens) <= 8:
                raise ValueError(f"alias for {entity} must contain 1–8 tokens")
            if alias_map.setdefault(alias_tokens, entity) != entity:
                raise ValueError(f"ambiguous entity alias: {alias}")
    return Corpus(tuple(parsed_documents), alias_map)


class EntityExtractor:
    """Resolve configured phrases using longest-match token boundaries."""

    def __init__(self, aliases: dict[tuple[str, ...], str]) -> None:
        self._aliases = dict(aliases)
        self._width = max(map(len, aliases), default=0)

    def extract(self, text: str) -> tuple[str, ...]:
        words = tokens(text)
        found: dict[str, None] = {}
        offset = 0
        while offset < len(words):
            for width in range(min(self._width, len(words) - offset), 0, -1):
                name = self._aliases.get(tuple(words[offset : offset + width]))
                if name:
                    found[name] = None
                    offset += width
                    break
            else:
                offset += 1
        return tuple(found)


def chunk_documents(documents: tuple[Document, ...]) -> tuple[Chunk, ...]:
    """Chunk on paragraphs and fall back to bounded word-window boundaries."""
    chunks = []
    for document in documents:
        number = 0
        for paragraph in re.split(r"\n\s*\n", document.text):
            remaining = paragraph.strip()
            while remaining:
                end = len(remaining)
                if end > CHUNK_SIZE:
                    boundary = remaining.rfind(" ", 0, CHUNK_SIZE + 1)
                    end = boundary if boundary > 0 else CHUNK_SIZE
                number += 1
                chunks.append(
                    Chunk(
                        f"{document.id}:{number}",
                        document.id,
                        document.title,
                        remaining[:end],
                    )
                )
                if len(chunks) > MAX_CHUNKS:
                    raise ValueError(f"corpus exceeds the {MAX_CHUNKS}-chunk limit")
                remaining = remaining[end:].strip()
    return tuple(chunks)
