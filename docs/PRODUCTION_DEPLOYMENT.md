# Production Deployment Guide for InferenceGuard

This guide covers deployment, containerization, and configuration management for InferenceGuard services.
The system provides real-time inferential privacy evaluation and prompt rewriting.
Services run in containerized environments with health probes and resource limits.

## Architecture Overview

InferenceGuard consists of two primary models and coordination layers:
1. Risk Classifier: RoBERTa multi-task encoder hosted on Hugging Face Hub (`AT707/InferenceGuard-Roberta-Risk` or `roberta-base` fallback) or served locally.
2. Rewriter Engine: Fine-tuned Qwen 1.5B causal LM hosted on Hugging Face Hub (`AT707/inferenceguard-rewriter-v1`) executing privacy-preserving rewriting.
3. API Gateway: FastAPI web service exposing REST endpoints, telemetry logging, and health checks.

## Deployment with Docker

Build the optimized multi-stage production container image:

```bash
docker build -t inference-guard-api:latest .
```

Run the container:

```bash
docker run -d \
    --name inference_guard \
    -p 8000:8000 \
    -e RISK_MODEL_ID="AT707/InferenceGuard-Roberta-Risk" \
    -e REWRITER_MODEL_ID="AT707/inferenceguard-rewriter-v1" \
    -e DEVICE="cpu" \
    inference-guard-api:latest
```

## Deployment with Docker Compose

For local development or single-node staging, use Docker Compose:

```bash
docker compose up -d
```

Verify service liveness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

## Health Probes and Monitoring

The API provides two dedicated probe endpoints:
- `/health`: Liveness probe returning HTTP 200 when the web process is running.
- `/ready`: Readiness probe verifying models are loaded in memory and hardware is initialized.

## Hosting the API with remote models (small instances)

The full image loads torch, ModernBERT and the Qwen adapter in-process and
needs more than 512 MB; a free Render instance runs out of memory at startup.
With `IG_MODEL_BACKEND=remote` the API does not load models. It calls hosted
endpoints over HTTP instead and runs in about 62 MB.

**Render (free tier), Python runtime:**

| setting | value |
|---|---|
| Build command | `pip install -r requirements-api.txt` |
| Start command | `uvicorn web.api:app --host 0.0.0.0 --port $PORT --workers 1` |
| Health check path | `/health` |
| `IG_MODEL_BACKEND` | `remote` |
| `PYTHON_VERSION` | `3.11.11` |
| `IG_RISK_ENDPOINT_URL` | risk classifier endpoint (see contract below) |
| `IG_REWRITER_ENDPOINT_URL` | rewriter endpoint (see contract below) |
| `IG_REMOTE_MODEL_TOKEN` | optional; sent as `Authorization: Bearer <token>` to both |
| `IG_REMOTE_TIMEOUT_S` | optional; default `30` |
| `IG_DEMO_MODE` | `true` only if the Business gateway tab should give simulated replies |

Keep one worker: conversation state is process-local.

**Endpoint contract.** Both endpoints receive `POST` with a JSON body.

- Risk: request `{"inputs": "<text>"}`. Response gives a probability in
  [0, 1] for each of `age`, `location`, `occupation`, `education`, as
  `{"age": 0.1, ...}`, `{"scores": {...}}`, or Hugging Face text-classification
  output `[{"label": "age", "score": 0.1}, ...]`. These are blended with the
  same rule floors the local model uses.
- Rewriter: request `{"inputs": "<text>", "instruction": "<optional>"}`.
  Response `{"rewritten_text": "..."}` or `[{"generated_text": "..."}]`.

**What happens when something is missing.**

| situation | behaviour |
|---|---|
| `IG_RISK_ENDPOINT_URL` unset | the UI and `/health` stay up (`model_online: false`); `/analyze`, `/rewrite`, `/v1/chat/completions` and `/v1/support/webhook` return 503 `model_offline`, and the UI shows "The model is currently offline. Please try again later." |
| risk endpoint errors or returns an unreadable shape | same 503 `model_offline` (details in the server log); rule scores are never substituted silently |
| `IG_REWRITER_ENDPOINT_URL` unset or failing | heuristic rewrites, labelled `heuristic` |
| rewriter endpoint answers | labelled `remote_rewriter` ("hosted rewriter"), not `qwen_adapter`, because the API cannot verify which model the endpoint serves |

The numbers in `reports/final/report.md` are for the pinned ModernBERT and
Qwen adapter revisions. A hosted deployment reproduces them only if its
endpoints serve those same revisions.
