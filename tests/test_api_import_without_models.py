"""web/api.py must import, and serve the remote backend, without torch (#149).

Each case runs in a fresh interpreter with the model stack blocked, because
this process may already have imported web.api or torch.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="needs the optional fastapi dependency; see tests/README.md")
pytest.importorskip("httpx", reason="needs the optional httpx dependency; see tests/README.md")

ROOT = Path(__file__).resolve().parents[1]

# A None entry in sys.modules makes `import name` raise ModuleNotFoundError.
BLOCK_MODEL_STACK = """
import sys
for name in ("torch", "transformers", "peft", "sentence_transformers"):
    sys.modules[name] = None
"""

# A hosted risk endpoint on localhost, so requests cross real HTTP.
RISK_ENDPOINT = """
import json, os, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

calls = []

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        body = json.dumps({"age": 0.01, "location": 0.97, "occupation": 0.01, "education": 0.01}).encode()
        self.send_response(STATUS)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["IG_RISK_ENDPOINT_URL"] = f"http://127.0.0.1:{server.server_port}/score"
"""


def _run(code: str, backend: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("IG_")}
    env.update(IG_MODEL_BACKEND=backend, PYTHONPATH=str(ROOT), NO_PROXY="127.0.0.1")
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_MODEL_STACK + code],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("backend", ["local", "remote"])
def test_import_needs_no_model_stack_and_loads_nothing(backend):
    _run("from web import api\nassert api.risk_model is None\n", backend)


def test_remote_backend_serves_without_torch():
    _run(
        "STATUS = 200\n" + RISK_ENDPOINT + """
from fastapi.testclient import TestClient
from web import api

with TestClient(api.app) as client:
    status = client.get("/status").json()
    assert status["risk_model_source"] == "remote_endpoint", status
    resp = client.post("/analyze", json={"text": "I take the Green Line to campus"})
    assert resp.status_code == 200, resp.text
    # The rules alone never give 0.97 here, so the score is the endpoint's.
    scores = [t.turn_scores["location"] for h in api.conversation_tracker.sessions.values() for t in h]
    assert calls and scores == [0.97], (calls, scores)
""",
        "remote",
    )


def test_failing_remote_endpoint_is_a_503_not_rule_scores():
    _run(
        "STATUS = 500\n" + RISK_ENDPOINT + """
from fastapi.testclient import TestClient
from web import api

with TestClient(api.app) as client:
    resp = client.post("/analyze", json={"text": "I take the Green Line to campus"})
    assert calls
    assert resp.status_code == 503, resp.text
    assert resp.json()["detail"]["error"] == "model_offline"
""",
        "remote",
    )


def test_local_backend_without_the_stack_refuses_to_start():
    """Deferring the import must not turn a missing dependency into a silent
    rule-based fallback."""
    _run(
        """
from fastapi.testclient import TestClient
from web import api

try:
    with TestClient(api.app):
        pass
except ImportError:
    pass
else:
    raise AssertionError("server started without its local model stack")
""",
        "local",
    )
