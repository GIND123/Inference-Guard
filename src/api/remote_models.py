"""HTTP clients for hosted risk and rewriter models.

Used when IG_MODEL_BACKEND=remote, so the API can run on a small instance
without torch and call models hosted elsewhere (for example a Hugging Face
Inference Endpoint serving the pinned ModernBERT and Qwen adapter revisions).

Neither client falls back silently. A risk endpoint failure raises
RemoteModelError, which the API turns into a 503 rather than quietly scoring
with rules and presenting that as the model. A rewriter failure is recorded in
``last_error`` and the caller's existing heuristic path is labelled as such.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx

ATTRIBUTES = ("age", "location", "occupation", "education")


class RemoteModelError(RuntimeError):
    """A configured remote model endpoint could not produce a usable answer."""


def _headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = os.getenv("IG_REMOTE_MODEL_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _timeout() -> float:
    try:
        return float(os.getenv("IG_REMOTE_TIMEOUT_S", "30"))
    except ValueError:
        return 30.0


def parse_risk_response(payload: Any) -> Dict[str, float]:
    """Accept the response shapes a hosted classifier commonly returns.

    - {"age": 0.1, "location": 0.7, ...}
    - {"scores": {"age": 0.1, ...}}
    - [{"label": "age", "score": 0.1}, ...]   (HF text-classification)
    - [[{"label": "age", "score": 0.1}, ...]] (HF, batched)
    """
    if isinstance(payload, dict) and isinstance(payload.get("scores"), dict):
        payload = payload["scores"]
    if isinstance(payload, list) and payload and isinstance(payload[0], list):
        payload = payload[0]
    if isinstance(payload, list):
        payload = {
            str(item.get("label", "")).lower(): item.get("score")
            for item in payload
            if isinstance(item, dict)
        }
    if not isinstance(payload, dict):
        raise RemoteModelError(f"unrecognised risk response type: {type(payload).__name__}")

    scores: Dict[str, float] = {}
    for attr in ATTRIBUTES:
        value = payload.get(attr)
        if value is None:
            raise RemoteModelError(f"risk response is missing '{attr}'")
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise RemoteModelError(f"risk score for '{attr}' is not a number") from exc
        if not 0.0 <= score <= 1.0:
            raise RemoteModelError(f"risk score for '{attr}' is outside [0, 1]: {score}")
        scores[attr] = score
    return scores


class RemoteRiskModel:
    """POSTs {"inputs": text} to a hosted risk classifier."""

    def __init__(self, url: str, client: Optional[httpx.Client] = None) -> None:
        self.url = url
        self._client = client or httpx.Client(timeout=_timeout())

    def scores(self, text: str) -> Dict[str, float]:
        try:
            resp = self._client.post(self.url, json={"inputs": text}, headers=_headers())
            resp.raise_for_status()
            return parse_risk_response(resp.json())
        except RemoteModelError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise RemoteModelError(f"risk endpoint request failed: {exc}") from exc


class RemoteRewriter:
    """POSTs {"inputs": text, "instruction": ...} to a hosted rewriter.

    Expects {"rewritten_text": "..."} or HF-style [{"generated_text": "..."}].
    Mirrors the parts of QwenRewriterInference the API relies on:
    ``rewrite``, ``is_adapter_loaded`` and ``last_error``.
    """

    is_adapter_loaded = True

    def __init__(self, url: str, client: Optional[httpx.Client] = None) -> None:
        self.url = url
        self.last_error: Optional[str] = None
        self._client = client or httpx.Client(timeout=_timeout())

    def rewrite(self, text: str, extra_instruction: Optional[str] = None, **_: Any) -> str:
        body: Dict[str, Any] = {"inputs": text}
        if extra_instruction:
            body["instruction"] = extra_instruction
        try:
            resp = self._client.post(self.url, json=body, headers=_headers())
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            self.last_error = f"rewriter endpoint request failed: {exc}"
            raise RemoteModelError(self.last_error) from exc

        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            payload = payload[0]
        out = None
        if isinstance(payload, dict):
            out = payload.get("rewritten_text") or payload.get("generated_text")
        if not isinstance(out, str) or not out.strip():
            self.last_error = "rewriter response has no rewritten_text"
            raise RemoteModelError(self.last_error)
        self.last_error = None
        return out
