"""The global rewrite trace holds the last caller's raw text. Demo mode must not expose it."""

import secrets

import pytest

pytest.importorskip("fastapi")

# web/api.py calls _init_risk_model() at module scope, so importing it needs
# the model stack whatever this module itself imports. Guarding on fastapi
# alone left these erroring on a partial install. See tests/README.md and #149.
pytest.importorskip("torch", reason="needs optional torch; see tests/README.md")
pytest.importorskip("transformers", reason="needs optional transformers; see tests/README.md")

from fastapi.testclient import TestClient  # noqa: E402

from web.api import app  # noqa: E402

client = TestClient(app)


def _analyze(text):
    return client.post(
        "/analyze",
        headers={"X-Session-Secret": secrets.token_hex(32)},
        json={"text": text, "session_id": f"dbg-{secrets.token_hex(4)}"},
    )


def test_demo_mode_alone_does_not_expose_trace(monkeypatch):
    monkeypatch.setenv("IG_DEMO_MODE", "true")
    monkeypatch.delenv("IG_DEBUG_TRACE", raising=False)
    resp = _analyze("I am a 34 year old nurse in Columbus, Ohio.")
    assert resp.status_code == 200
    assert resp.json().get("debug_info") is None
    assert client.get("/debug/last_rewrite").status_code == 404


def test_debug_trace_flag_enables_it(monkeypatch):
    monkeypatch.setenv("IG_DEBUG_TRACE", "true")
    resp = _analyze("I am a 34 year old nurse in Columbus, Ohio.")
    assert resp.status_code == 200
    assert client.get("/debug/last_rewrite").status_code == 200
