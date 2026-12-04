"""Hosted UI with no model: the page stays up, model routes say the model is offline."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="needs the optional fastapi dependency; see tests/README.md")
from fastapi.testclient import TestClient

from src.api.remote_models import RemoteModelError
from web import api
from web.api import app

OFFLINE = {"error": "model_offline", "message": "The model is currently offline. Please try again later."}


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("IG_MODEL_BACKEND", "remote")
    monkeypatch.setattr(api, "get_risk_model", lambda: None)
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "path, body",
    [
        ("/analyze", {"text": "I take the Green Line to campus"}),
        ("/rewrite", {"text": "I take the Green Line to campus"}),
        ("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/support/webhook", {"message": "hi"}),
    ],
)
def test_model_routes_say_offline(offline, path, body):
    resp = offline.post(path, json=body)
    assert resp.status_code == 503
    assert resp.json()["detail"] == OFFLINE


def test_ui_and_health_stay_up_and_report_offline(offline):
    assert offline.get("/").status_code == 200
    health = offline.get("/health")
    assert health.status_code == 200
    assert health.json()["model_online"] is False


def test_failing_remote_model_reads_as_offline(monkeypatch):
    monkeypatch.setenv("IG_MODEL_BACKEND", "remote")

    def broken(_text):
        raise RemoteModelError("risk endpoint request failed: 502")

    monkeypatch.setattr(api, "get_risk_model", lambda: broken)
    with TestClient(app, raise_server_exceptions=False) as c:
        resp = c.post("/analyze", json={"text": "I take the Green Line to campus"})
    assert resp.status_code == 503
    assert resp.json()["detail"] == OFFLINE


def test_local_backend_is_not_gated(monkeypatch):
    monkeypatch.setenv("IG_MODEL_BACKEND", "local")
    monkeypatch.setattr(api, "get_risk_model", lambda: None)
    assert api.model_online() is True
