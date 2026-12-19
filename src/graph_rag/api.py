"""Single-corpus ASGI deployment with an authenticated query endpoint."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from secrets import compare_digest

import anyio
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .assistant import KnowledgeAssistant
from .corpus import load_corpus
from .retrieval import Retriever

MAX_REQUEST_BYTES = 16_384
BODY_TIMEOUT_SECONDS = 5
TOKEN_FORMAT = re.compile(r"[A-Za-z0-9_-]{32,256}")


def _json(payload: dict, status: int = 200, **headers: str) -> JSONResponse:
    return JSONResponse(
        payload, status_code=status, headers={"Cache-Control": "no-store", **headers}
    )


def _health(request: Request) -> JSONResponse:
    return _json({"status": "ready"})


async def _ask(request: Request) -> JSONResponse:

    authorization = request.headers.getlist("authorization")
    if len(authorization) != 1 or not compare_digest(
        authorization[0].encode("latin-1"), request.app.state.authorization
    ):
        return _json({"error": "unauthorized"}, 401, **{"WWW-Authenticate": "Bearer"})
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return _json({"error": "expected application/json"}, 415)

    body = bytearray()
    try:
        with anyio.fail_after(BODY_TIMEOUT_SECONDS):
            async for block in request.stream():
                if len(body) + len(block) > MAX_REQUEST_BYTES:
                    return _json({"error": "request body too large"}, 413)
                body.extend(block)
    except TimeoutError:
        return _json({"error": "request body timeout"}, 408)
    except ClientDisconnect:
        return _json({"error": "request disconnected"}, 400)

    try:
        value = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        return _json({"error": "malformed JSON"}, 400)
    if not isinstance(value, dict) or value.keys() - {"question", "mode", "top_k"}:
        return _json({"error": "expected a question with optional mode and top_k"}, 422)

    try:
        answer = await run_in_threadpool(
            request.app.state.assistant.ask,
            value.get("question"),
            mode=value.get("mode", "hybrid"),
            top_k=value.get("top_k", 5),
        )
    except ValueError:
        return _json({"error": "invalid question, retrieval mode, or top_k"}, 422)
    return _json({"answer": answer.text, "citations": [asdict(item) for item in answer.citations]})


def create_app() -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        token = os.environ.get("GRAPH_RAG_BEARER_TOKEN", "")
        if TOKEN_FORMAT.fullmatch(token) is None:
            raise RuntimeError("GRAPH_RAG_BEARER_TOKEN must be a 32–256 character URL-safe token")
        path = os.environ.get("GRAPH_RAG_CORPUS")
        app.state.assistant = KnowledgeAssistant(
            Retriever(load_corpus(Path(path) if path else None))
        )
        app.state.authorization = f"Bearer {token}".encode("ascii")
        yield

    return Starlette(
        routes=[
            Route("/readyz", _health, methods=["GET"]),
            Route("/v1/ask", _ask, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
