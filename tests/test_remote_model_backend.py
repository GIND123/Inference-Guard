"""Remote model backend (IG_MODEL_BACKEND=remote).

The guard here is honesty: a hosted model that fails or answers in a shape we
cannot read must surface as an error, never as quietly substituted scores.
"""

import json

import pytest

httpx = pytest.importorskip("httpx")

from src.api.remote_models import (  # noqa: E402
    RemoteModelError,
    RemoteRewriter,
    RemoteRiskModel,
    parse_risk_response,
)

SCORES = {"age": 0.1, "location": 0.8, "occupation": 0.3, "education": 0.6}


@pytest.mark.parametrize(
    "payload",
    [
        SCORES,
        {"scores": SCORES},
        [{"label": k.upper(), "score": v} for k, v in SCORES.items()],
        [[{"label": k, "score": v} for k, v in SCORES.items()]],
    ],
)
def test_risk_response_shapes(payload):
    assert parse_risk_response(payload) == SCORES


@pytest.mark.parametrize(
    "payload",
    [
        {"age": 0.1, "location": 0.8, "occupation": 0.3},  # missing attribute
        {**SCORES, "age": 1.7},  # not a probability
        {**SCORES, "age": "high"},
        "oops",
    ],
)
def test_risk_response_rejects_bad_payloads(payload):
    with pytest.raises(RemoteModelError):
        parse_risk_response(payload)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_risk_model_sends_text_and_token(monkeypatch):
    monkeypatch.setenv("IG_REMOTE_MODEL_TOKEN", "secret")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=SCORES)

    model = RemoteRiskModel("https://risk.example/score", client=_client(handler))
    assert model.scores("I take the Green Line") == SCORES
    assert seen == {"auth": "Bearer secret", "body": {"inputs": "I take the Green Line"}}


def test_risk_model_server_error_raises():
    model = RemoteRiskModel("https://risk.example/score", client=_client(lambda r: httpx.Response(500)))
    with pytest.raises(RemoteModelError):
        model.scores("text")


def test_rewriter_returns_text_and_passes_instruction():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=[{"generated_text": "I take public transit"}])

    rw = RemoteRewriter("https://rw.example/rewrite", client=_client(handler))
    assert rw.rewrite("I take the Green Line", extra_instruction="drop the city") == "I take public transit"
    assert seen == {"inputs": "I take the Green Line", "instruction": "drop the city"}
    assert rw.last_error is None


@pytest.mark.parametrize("response", [httpx.Response(502), httpx.Response(200, json={"rewritten_text": "  "})])
def test_rewriter_failure_is_recorded_not_hidden(response):
    rw = RemoteRewriter("https://rw.example/rewrite", client=_client(lambda r: response))
    with pytest.raises(RemoteModelError):
        rw.rewrite("text")
    assert rw.last_error


def test_heuristic_rewriter_is_importable_without_torch():
    """The slim (remote) install has no torch. The heuristic path 500'd on every
    high-risk message when it borrowed QwenRewriterInference's static fallback."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    banned = {"torch", "transformers", "peft", "src.rewriter.inference"}
    for rel in ("src/rewriter/heuristic.py", "src/api/remote_models.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert not any(name == b or name.startswith(b + ".") for b in banned), f"{rel} imports {name}"

    api = (root / "web/api.py").read_text(encoding="utf-8")
    assert "from src.rewriter.inference import QwenRewriterInference\n    bank_cand" not in api


def test_heuristic_rewrite_neutralizes_a_cue():
    from src.rewriter.heuristic import heuristic_rewrite

    out = heuristic_rewrite("Call me at 410-555-1234 tomorrow.")
    assert "555-1234" not in out
