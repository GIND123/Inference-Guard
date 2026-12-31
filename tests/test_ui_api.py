"""Tests for Milestone 4: UI and Colab Integration (F12, F13, F14).

Verifies FastAPI /analyze and /rewrite endpoints, static HTML mounting,
Colab tunneling fallbacks, and code compliance / code compliance compliance.
"""

from __future__ import annotations

from pathlib import Path
import pytest

pytest.importorskip(
    "fastapi",
    reason="needs the optional fastapi dependency; see tests/README.md",
)

# web/api.py calls _init_risk_model() at module scope, so importing it needs
# the model stack whatever this module itself imports. Guarding on fastapi
# alone left these erroring on a partial install. See tests/README.md and #149.
pytest.importorskip("torch", reason="needs optional torch; see tests/README.md")
pytest.importorskip("transformers", reason="needs optional transformers; see tests/README.md")

from fastapi.testclient import TestClient  # noqa: E402

from web.api import app, launch_tunnel  # noqa: E402


@pytest.fixture
def client():
    return TestClient(app)


def test_api_health_endpoint(client):
    """Verify health endpoint reports actual loaded state.

    /health intentionally reports 'ok' only when a trained/hosted risk model is
    loaded, and 'degraded' when it falls back to the rule-based estimate (see
    web.api.health_check and docs/engineering/production-readiness.md section 7).
    In CI no trained checkpoint/adapter is present, so 'degraded' is the correct,
    expected status. Both are HTTP 200 (strict mode via IG_REQUIRE_MODEL is a
    separate, opt-in 503 path). Assert the contract, not a hardcoded 'ok'.
    """
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"ok", "degraded"}
    # status must agree with whether a real model loaded.
    expected_status = "ok" if data["risk_model_loaded"] else "degraded"
    assert data["status"] == expected_status
    assert data["risk_model_source"] == (
        "model" if data["risk_model_loaded"] else "fallback_rule_based"
    )
    assert "version" in data


def test_api_analyze_endpoint_conformance(client):
    """Verify /analyze endpoint returns all required fields in AnalyzeResponse."""
    payload = {
        "text": "I am 26 years old living in Denver, CO and working as a software engineer.",
        "session_id": "test_session_ui",
        "user_id": "user_ui_test",
    }
    resp = client.post("/analyze", json=payload)
    assert resp.status_code == 200

    data = resp.json()
    assert "risk_summary" in data
    assert "rewritten_text" in data
    assert "presidio_text" in data
    assert "utility_metrics" in data
    assert "turn_record" in data

    # Verify risk_summary matches src.product.risk_bands.RiskSummary contract
    risk = data["risk_summary"]
    assert "overall" in risk
    assert "overall_band" in risk
    assert risk["overall_band"] in ("LOW", "MEDIUM", "HIGH")
    assert "scores" in risk
    assert "age" in risk["scores"]
    assert "location" in risk["scores"]

def test_api_analyze_endpoint_passthrough(client):
    """Verify /analyze endpoint bypasses rewrite when risk is LOW (State C)."""
    payload = {
        "text": "This is a completely safe and generic sentence.",
        "session_id": "test_passthrough",
    }
    resp = client.post("/analyze", json=payload)
    assert resp.status_code == 200

    data = resp.json()
    assert data["risk_summary"]["overall_band"] == "LOW"
    assert data["rewritten_text"] == payload["text"]
    assert data["utility_metrics"]["cosine_similarity"] == 1.0

    # Verify utility metrics
    util = data["utility_metrics"]
    assert "cosine_similarity" in util
    assert "nli_forward" in util
    assert "utility_score" in util

    # Verify turn record
    turn = data["turn_record"]
    assert turn["session_id"] == "test_passthrough"
    assert "joint_entropy" in turn
    assert "leakage_delta" in turn


def test_api_analyze_validation_error(client):
    """Verify /analyze rejects empty text with 400 or 422."""
    resp = client.post("/analyze", json={"text": "   "})
    assert resp.status_code in (400, 422)


def test_api_rewrite_endpoint(client):
    """Verify /rewrite endpoint returns rewritten text and utility scores."""
    payload = {
        "text": "I am 26 years old living in Denver, CO.",
        "max_risk": 0.30,
    }
    resp = client.post("/rewrite", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "rewritten_text" in data
    assert "utility_metrics" in data
    assert data["rewritten_text"] != ""


def test_api_static_html_served(client):
    """Verify web root serves the minimalist HTML interface."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "InferenceGuard" in resp.text
    assert "text-input" in resp.text
    assert "analyze-btn" in resp.text


def test_launch_tunnel_fallback():
    """Verify launch_tunnel returns a valid URL string without crashing."""
    url = launch_tunnel(port=8000, tunnel_type="invalid_tunnel_type")
    assert url.startswith("http")


def test_validated_thresholds_exports_and_wiring():
    """Verify validated thresholds are exported and wired correctly."""
    from src.product.thresholds import (
        PROVISIONAL_CUE_IMPORTANCE_FLOOR,
        PROVISIONAL_MAX_RISK_THRESHOLD,
        PROVISIONAL_MIN_COSINE_THRESHOLD,
        get_provisional_thresholds,
    )
    from web.api import RewriteRequest

    thresholds = get_provisional_thresholds()
    assert thresholds["max_risk_threshold"] == PROVISIONAL_MAX_RISK_THRESHOLD
    assert thresholds["min_cosine_threshold"] == PROVISIONAL_MIN_COSINE_THRESHOLD
    assert thresholds["cue_importance_floor"] == PROVISIONAL_CUE_IMPORTANCE_FLOOR

    req = RewriteRequest(text="Hello world")
    assert req.max_risk == PROVISIONAL_MAX_RISK_THRESHOLD


def test_api_analyze_delegates_to_privacy_report_and_comparison(client):
    """Verify /analyze includes privacy_report, comparison, verdict, and is_win."""
    payload = {
        "text": "I am 26 years old living in Denver, CO and working as a software engineer.",
        "session_id": "test_delegation",
    }
    resp = client.post("/analyze", json=payload)
    assert resp.status_code == 200

    data = resp.json()
    assert "privacy_report" in data
    assert "comparison" in data
    assert "verdict" in data
    assert "is_win" in data

    report = data["privacy_report"]
    assert "explicit" in report
    assert "inferential" in report
    assert "count" in report["explicit"]
    assert "hard_count" in report["explicit"]

    comp = data["comparison"]
    assert "verdict" in comp
    assert "inferential_before" in comp
    assert "inferential_after" in comp
    assert "inferential_delta" in comp
    assert comp["verdict"] in ("improved", "improved_with_cost", "explicit_pii_remains", "no_change", "worse")


def test_explicit_pii_veto_enforced():
    """Verify domain contract Rule 2: remaining explicit PII vetoes a win."""
    from src.product.report import PiiSpan, compare, compose

    before = compose(
        pii_spans=[PiiSpan("PERSON", 0, 8), PiiSpan("EMAIL_ADDRESS", 10, 26)],
        risk_scores={"location": 0.85, "age": 0.90},
    )
    # Rewrite reduced inferential risk to low, but left the email address intact
    after = compose(
        pii_spans=[PiiSpan("EMAIL_ADDRESS", 10, 26)],
        risk_scores={"location": 0.05, "age": 0.10},
    )
    comp = compare(before=before, after=after)
    assert comp.verdict == "explicit_pii_remains"
    assert comp.is_win is False
    assert comp.hard_pii_remaining == 1


def test_api_delete_session_clears_state_and_is_idempotent(client):
    """Verify DELETE /session/{id} clears tracked state and is idempotent."""
    from web.api import conversation_tracker

    session_id = "delete_flow_session"
    # Create session state via /analyze.
    resp = client.post(
        "/analyze",
        json={
            "text": "I am 26 years old living in Denver, CO and working as a software engineer.",
            "session_id": session_id,
        },
    )
    assert resp.status_code == 200
    assert conversation_tracker.get_history(session_id)

    # First DELETE clears present state.
    resp = client.delete(f"/session/{session_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {"session_id": session_id, "cleared": True}
    assert conversation_tracker.get_history(session_id) == []

    # Second DELETE is idempotent: still 200 with cleared False.
    resp = client.delete(f"/session/{session_id}")
    assert resp.status_code == 200
    assert resp.json() == {"session_id": session_id, "cleared": False}


def test_api_delete_unknown_session_idempotent(client):
    """Verify DELETE /session/{id} returns 200 cleared=False for an unknown session."""
    resp = client.delete("/session/never_created_session")
    assert resp.status_code == 200
    assert resp.json() == {"session_id": "never_created_session", "cleared": False}


def test_cors_allow_credentials_rule():
    """Verify wildcard origins disable credentials while explicit origins allow them."""
    from web.api import cors_allow_credentials

    # Wildcard (demo convenience default) -> no credentialed wildcard.
    assert cors_allow_credentials(["*"]) is False
    assert cors_allow_credentials([]) is False
    assert cors_allow_credentials(["https://ok.example", "*"]) is False

    # Explicit allow-list -> credentials permitted.
    assert cors_allow_credentials(["https://app.example.com"]) is True
    assert cors_allow_credentials(
        ["https://app.example.com", "https://admin.example.com"]
    ) is True


def test_no_literal_030_threshold_floats_in_web_api():
    """Verify that no literal 0.30 floats remain in web/api.py."""
    import re
    api_path = Path(__file__).resolve().parents[1] / "web" / "api.py"
    content = api_path.read_text(encoding="utf-8")
    matches = re.findall(r"\b0\.30\b", content)
    assert len(matches) == 0, f"Found literal 0.30 in web/api.py: {matches}"


