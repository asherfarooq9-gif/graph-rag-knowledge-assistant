import pytest
from starlette.testclient import TestClient

from graph_rag.api import MAX_REQUEST_BYTES, create_app

DEMO_TOKEN = "x" * 32
HEADERS = {"Authorization": f"Bearer {DEMO_TOKEN}"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GRAPH_RAG_BEARER_TOKEN", DEMO_TOKEN)
    monkeypatch.delenv("GRAPH_RAG_CORPUS", raising=False)
    with TestClient(create_app()) as session:
        yield session


def test_startup_requires_a_configured_token(monkeypatch):
    monkeypatch.delenv("GRAPH_RAG_BEARER_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="GRAPH_RAG_BEARER_TOKEN"), TestClient(create_app()):
        pytest.fail("service started without authentication")


def test_ready_probe_and_authenticated_grounded_answer(client):
    assert client.get("/readyz").json() == {"status": "ready"}
    response = client.post(
        "/v1/ask",
        headers=HEADERS,
        json={"question": "Which team owns Orion API and how should I page them?"},
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert set(payload) == {"answer", "citations"}
    assert [citation["chunk_id"] for citation in payload["citations"]] == [
        "orion-ownership:1",
        "paging:1",
    ]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_unauthorized_requests_receive_no_evidence(client, headers):
    response = client.post("/v1/ask", headers=headers, json={"question": "Orion API"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"error": "unauthorized"}


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (b"x" * (MAX_REQUEST_BYTES + 1), 413),
        (b"not json", 400),
        (b"[" * 2000, 400),
        (b'{"question": "Orion API", "top_k": true}', 422),
        (b'{"question": "Orion API", "retrieval": "unrequested"}', 422),
        (b'{"question": ["Orion API"]}', 422),
    ],
)
def test_rejects_invalid_requests(client, payload, status):
    response = client.post(
        "/v1/ask", headers=HEADERS | {"Content-Type": "application/json"}, content=payload
    )

    assert response.status_code == status
    assert set(response.json()) == {"error"}


def test_rejects_unsupported_media_type(client):
    response = client.post("/v1/ask", headers=HEADERS, content=b"plain text")

    assert response.status_code == 415
