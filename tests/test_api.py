from __future__ import annotations

from fastapi.testclient import TestClient

import policy_rag.api as api_mod
from policy_rag.schemas import Citation, PolicyAnswer

client = TestClient(api_mod.app)


class _StubChain:
    def __init__(self, result: PolicyAnswer | None = None, exc: Exception | None = None) -> None:
        self.result = result
        self.exc = exc

    def invoke(self, _payload: dict[str, str]) -> PolicyAnswer:
        if self.exc is not None:
            raise self.exc
        assert self.result is not None
        return self.result


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_answered_shape(monkeypatch) -> None:
    stub = _StubChain(
        result=PolicyAnswer(
            reasoning="Paternity leave entitlement is stated in section 2.",
            refused=False,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="Fathers and partners receive **10 working days** of paternity leave at full pay.",
                )
            ],
        )
    )
    monkeypatch.setattr(api_mod.pipeline.generator, "chain", stub)

    response = client.post(
        "/ask", json={"question": "How much paternity leave do I get?"}
    )
    assert response.status_code == 200

    body = response.json()
    assert body["question"] == "How much paternity leave do I get?"
    assert body["answered"] is True
    assert isinstance(body["answer"], str)
    assert len(body["citations"]) == 1


def test_ask_validation_error_shape() -> None:
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
    assert response.json() == {"error": "question missing, empty, or too long"}


def test_ask_internal_error_shape(monkeypatch) -> None:
    monkeypatch.setattr(
        api_mod.pipeline.generator,
        "chain",
        _StubChain(exc=RuntimeError("provider unavailable")),
    )
    response = client.post(
        "/ask", json={"question": "How much paternity leave do I get?"}
    )
    assert response.status_code == 500
    assert response.json() == {"error": "internal server error"}
