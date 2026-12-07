from __future__ import annotations

from fastapi.testclient import TestClient

from policy_rag.api import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_answered_shape() -> None:
    response = client.post(
        "/ask", json={"question": "How much paternity leave do I get?"}
    )
    assert response.status_code == 200

    body = response.json()
    assert body["question"] == "How much paternity leave do I get?"
    assert isinstance(body["answered"], bool)
    assert isinstance(body["answer"], str)
    assert isinstance(body["citations"], list)


def test_ask_validation_error_shape() -> None:
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
    assert response.json() == {"error": "question missing, empty, or too long"}
