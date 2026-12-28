# Python API reference

This page documents the reusable Python interfaces in `src/`. The signatures
below are taken from the code on `main`. Docstrings in each module carry more
detail.

**Contents**

- [Before you start](#before-you-start)
- [Quick start](#quick-start)
- [End-to-end pipeline](#end-to-end-pipeline): `src.pipeline`
- [Risk estimation](#risk-estimation): `src.risk_model`
- [Rewriting](#rewriting): `src.rewriter`
- [Explicit PII baseline](#explicit-pii-baseline): `src.evaluation.presidio_baseline`
- [Privacy report and risk bands](#privacy-report-and-risk-bands): `src.product`
- [Multi-turn conversations](#multi-turn-conversations): `src.conversation`
- [Evaluation](#evaluation): `src.evaluation`
- [Data](#data): `src.data`
- [Shared data types](#shared-data-types): `src.contracts.schemas`
- [Remote models and the support SDK](#remote-models-and-the-support-sdk)
- [HTTP API](#http-api)

## Before you start

**Import path.** Modules are imported from the `src` package, for example
`from src.pipeline import InferenceGuardPipeline`. Install the repository
with `pip install -e .`, or run from the repository root with `PYTHONPATH=.`.

**Which parts need what.**

| Needs only the standard library and pydantic | Needs `torch` and `transformers` |
|---|---|
| `src.product` (reports, bands, thresholds) | `src.risk_model.predict`, `src.risk_model.attribution` |
| `src.rewriter.heuristic` | `src.rewriter.inference`, `src.rewriter.prompt_baseline` |
| `src.evaluation.presidio_baseline` (regex fallback without Presidio) | `src.evaluation.attacker` (when it loads the model) |
| `src.evaluation.utility.check_degeneracy` | `src.evaluation.utility` and `utility_metrics` (when they load models) |
| `src.conversation.state` | `src.pipeline` |
| `src.data.splits`, `src.data.promptpai`, `src.data.dataset_pin` | |

**Fallbacks.** Many classes take `load_model=False` or `load_models=False` by
default and then use a rule-based fallback. Each reports which path it took
(for example `mode` or `backend`). Check that value before reporting a number:
a fallback result is not a model result.

**Attributes.** Four attributes are scored throughout: `age`, `location`,
`occupation` and `education` (`src.contracts.schemas.AttributeName`).

## Quick start

These examples run on a CPU without downloading any model.

```python
from src.product.risk_bands import summarize, describe
from src.product.report import compose, compare, render_comparison
from src.rewriter.heuristic import heuristic_rewrite

text = "My co-op ends in December, and I take the Green Line to campus most mornings."

# Turn per-attribute risk scores (from any risk model) into a user-facing summary.
summary = summarize({"age": 0.62, "location": 0.81, "occupation": 0.35, "education": 0.70})
print(describe(summary))
# HIGH inference risk: an attacker reading this message could plausibly infer
# your location, education, age and occupation.

# Rule-based rewrite (the neural rewriter is shown further down).
print(heuristic_rewrite(text))
# My work placement ends in December, and I take public transportation to campus most mornings.

# Grade a rewrite: explicit PII and inferential risk are kept separate.
before = compose(risk_scores={"age": 0.62, "location": 0.81, "occupation": 0.35, "education": 0.70})
after = compose(risk_scores={"age": 0.20, "location": 0.15, "occupation": 0.30, "education": 0.25})
result = compare(before, after, utility=0.9)
print(result.verdict, result.is_win)   # improved True
print(render_comparison(result))
```

With models (downloads from the Hugging Face Hub):

```python
from src.pipeline import InferenceGuardPipeline

pipeline = InferenceGuardPipeline.from_pretrained(
    risk_model_id="AT707/inferenceguard-modernbert-risk",
    device="cpu",
    load_rewriter_weights=False,   # True loads the Qwen rewriter; False uses the rule-based fallback
)
response = pipeline.process_turn("conversation-1", text)
print(response.protected_text)
print(response.risk_before.overall_risk_band, "->", response.risk_after.overall_risk_band)
```

> **Pass `risk_model_id` explicitly.** Called with no arguments,
> `from_pretrained()` defaults to `AT707/InferenceGuard-Roberta-Risk`, a
> checkpoint the project found was never trained. The served default
> elsewhere is `AT707/inferenceguard-modernbert-risk`.

---

## End-to-end pipeline

### `src.pipeline.InferenceGuardPipeline`

Runs one conversation turn through pseudonymisation, risk scoring, rewriting,
re-scoring, a utility check, and cumulative leakage tracking.

```python
InferenceGuardPipeline(
    pseudonym_manager=None,     # default: DeterministicPseudonymManager()
    risk_estimator=None,        # required before process_turn; e.g. CalibratedRiskPredictor
    cue_attributor=None,        # optional; e.g. SyntaxAlignedCueAttributor
    rewriter_service=None,      # default: QwenPrivacyRewriterService()
    utility_evaluator=None,     # default: BidirectionalUtilityEvaluator()
    leakage_tracker=None,       # default: BayesianConversationLeakageTracker()
    session_ttl_seconds: int = 3600,
)
```

| Method | Returns | Purpose |
|---|---|---|
| `from_pretrained(risk_model_id=None, rewriter_model_id=None, device="cpu", load_rewriter_weights=False)` | `InferenceGuardPipeline` | Build a pipeline from Hub model IDs. Reads `RISK_MODEL_ID` and `REWRITER_MODEL_ID` when arguments are omitted |
| `process_turn(conversation_id, message, mode=RewriteMode.BALANCED_SFT, commit_to_session=True)` | `ProtectionResponse` | Protect one message. `commit_to_session=False` scores without updating the conversation |
| `get_or_create_session(conversation_id)` | `ConversationState` | Fetch or start a conversation |
| `reset_session(conversation_id)` | `None` | Clear a conversation and its pseudonyms |

Constructed directly, `risk_estimator` is `None` and `process_turn` raises
`AttributeError`. Pass a risk estimator, or use `from_pretrained`.

Sessions live in process memory and expire after `session_ttl_seconds`. Run
one worker per process; see
[known limitations](engineering/known-limitations.md).

---

## Risk estimation

### `src.risk_model.predict.CalibratedRiskPredictor`

Scores how inferable each attribute is, with per-attribute temperature
calibration.

```python
CalibratedRiskPredictor.from_pretrained(
    model_name_or_path: str,                  # local path or Hub ID
    tokenizer_name_or_path: str | None = None,
    scaler: AttributeTemperatureScaler | None = None,
    device: str | None = None,                # default: cuda if available, else cpu
) -> CalibratedRiskPredictor
```

| Method | Returns | Purpose |
|---|---|---|
| `predict(text)` | `RiskReport` | Calibrated per-attribute risk, without cues |
| `predict_with_cues(text, attributor=None, explicit_pii_counts=None)` | `RiskReport` | Adds the text spans that drive each score |

The encoder reads at most 512 tokens. Longer text is truncated, so the score
then describes only its start.

### `src.risk_model.attribution.SyntaxAlignedCueAttributor`

Finds which phrases drive a risk score, using Integrated Gradients merged to
whole words.

```python
SyntaxAlignedCueAttributor(model, tokenizer, scaler, ig_steps: int = 16, device: str = ...)
    .extract_cues(text: str, target_attributes: list[AttributeName], top_k_per_attribute: int = 3)
    -> list[AttributedCue]
```

### `src.risk_model.taxonomy.normalize_to_taxonomy_label`

```python
normalize_to_taxonomy_label(attr: AttributeName, raw_val: object) -> str
```

Maps a free-text value, such as `"Masters in Computer Science"`, to its coarse
label, such as `"master"`.

---

## Rewriting

### `src.rewriter.heuristic.heuristic_rewrite`

```python
heuristic_rewrite(text: str) -> str
```

A rule-based rewriter driven by the phrase lists in `data/rewriter/personas/`.
It needs no torch and serves as the floor that model-based rewriters must
beat.

### `src.rewriter.inference.QwenRewriterInference`

Loads Qwen2.5 with the LoRA privacy adapter.

```python
QwenRewriterInference(
    model_name_or_path: str = DEFAULT_BASE_MODEL,
    adapter_path: str | None = "artifacts/rewriter_qlora",
    adapter_revision: str | None = None,
    device: str | None = None,
    load_in_4bit: bool = False,            # NF4 quantisation, CUDA only
    torch_dtype: torch.dtype | None = None,
    system_prompt: str | None = None,      # default: src.rewriter.prompting
)
```

| Method | Returns | Purpose |
|---|---|---|
| `rewrite(text, max_new_tokens=128, temperature=0.0, do_sample=False, extra_instruction=None)` | `str` | Rewrite one text (greedy by default) |
| `batch_rewrite(texts, max_new_tokens=128, batch_size=4)` | `list[str]` | Rewrite many texts |
| `is_adapter_loaded()` | `bool` | Whether the adapter is in use, or only the base model |
| `unload()` | `None` | Free the model and GPU memory. Also usable as a context manager |

### `src.rewriter.inference.QwenPrivacyRewriterService`

The rewriter used by the pipeline. It keeps pseudonym tokens intact and
reports latency.

```python
QwenPrivacyRewriterService(base_model_name=DEFAULT_BASE_MODEL, adapter_dir=None,
                           device=None, model=None, tokenizer=None, load_model=False)
    .protect(pseudonymized_text: str, risk_report, conversation_state, mode="balanced_sft")
    -> tuple[str, float]    # (protected text, latency in ms)
```

With `load_model=False` it uses the rule-based fallback.

### `src.rewriter.prompt_baseline.PromptBaselineRewriter`

The same base model with the system prompt only and no fine-tuning. Use it as
a baseline.

```python
PromptBaselineRewriter(model_name=DEFAULT_BASE_MODEL, device=None, base_model=None, tokenizer=None)
    .rewrite(text, risk_report=None, conversation_state=None) -> tuple[str, float]
```

---

## Explicit PII baseline

### `src.evaluation.presidio_baseline.PresidioBaseline`

Microsoft Presidio redaction, with a regex fallback when Presidio is not
installed.

```python
PresidioBaseline(use_presidio_if_available: bool = True, analyzer=None)
```

| Method | Returns | Purpose |
|---|---|---|
| `redact(text)` | `str` | Replace explicit identifiers, for example `<EMAIL>` |
| `extract_entities(text)` | `list[str]` | Entity types found |
| `classify_hardness(text)` | `str` | `"direct"`, `"indirect"` or `"complicated"` |
| `analyze_sample(text)` | `RedactionResult` | All of the above in one call |
| `evaluate_stratified(samples, inference_detector=None)` | `dict` | Results broken down by hardness |

```python
from src.evaluation.presidio_baseline import PresidioBaseline
PresidioBaseline(use_presidio_if_available=False).redact("Email me at jane@example.com")
# 'Email me at <EMAIL>'
```

`get_shared_analyzer()` and `get_shared_anonymizer()` return process-wide
cached Presidio engines, so the large spaCy model is not loaded twice.

---

## Privacy report and risk bands

These modules turn scores into what a user sees, and they enforce the
project's reporting rules in code: explicit PII and inferential risk are
never merged, and remaining identifiers prevent a "protected" verdict.

### `src.product.risk_bands`

| Function | Returns | Purpose |
|---|---|---|
| `summarize(scores, cues=(), leakage_delta=None)` | `RiskSummary` | Per-attribute bands, primary attribute, top cues |
| `band_for(score)` | `Band` | `LOW`, `MEDIUM` or `HIGH` for one score |
| `describe(summary)` | `str` | One-line plain-English warning |
| `format_delta(before, after)` | `dict[str, float]` | Per-attribute change |

`Cue(span, attribute, importance, start=None, end=None)` describes one
evidence span.

### `src.product.report`

| Function | Returns | Purpose |
|---|---|---|
| `compose(pii_spans=(), risk_scores=None, cues=(), leakage_delta=None)` | `PrivacyReport` | Build a report from a PII result and a risk result |
| `compare(before, after, utility=None, utility_floor=0.70)` | `Comparison` | Grade a rewrite |
| `render(report)` | `str` | Text risk panel |
| `render_comparison(comparison)` | `str` | Text before/after panel, led by the verdict |

`Comparison.verdict` is one of `"improved"`, `"improved_with_cost"`,
`"explicit_pii_remains"`, `"no_change"` or `"worse"`. `PiiSpan` stores
offsets and entity type, never the text itself.

### `src.product.thresholds`

Fits band edges per attribute from validation data, instead of using the
global defaults.

| Function | Returns |
|---|---|
| `fit_attribute(attribute, y_true, y_prob, high_precision=..., low_recall=...)` | `ThresholdFit` |
| `fit_thresholds(y_true, y_prob, **kwargs)` | `dict[str, ThresholdFit]` |
| `band_for(score, fit)` | `Band` |
| `expected_calibration_error(y_true, y_prob, bins=10)` | `float` |
| `summarize(fits)` | `str` (table including caveats) |
| `get_provisional_thresholds()` | `dict[str, float]` (uncalibrated runtime defaults) |

`ThresholdFit.usable` is `False` when there was too little data to trust the
fit.

---

## Multi-turn conversations

Individually harmless messages can add up. These classes track that.

### `src.conversation.state.ConversationTracker`

Tracks cumulative per-attribute risk across turns. Any scoring function can
be plugged in.

```python
ConversationTracker(
    risk_estimator_fn: Callable[[str], dict[str, float]] | None = None,  # default: rule-based estimate
    entropy_threshold: float = 1.5,
    high_risk_threshold: float = 0.6,
)
```

| Method | Returns |
|---|---|
| `add_turn(raw_text, session_id="default", now=None)` | `TurnRiskRecord` |
| `get_history(session_id="default")` | `list[TurnRiskRecord]` |
| `reset_session(session_id="default")`, `delete_session(session_id="default")` | `None`, `bool` |
| `evict_idle(ttl_seconds=None, max_sessions=None, now=None)` | `list[str]` (evicted IDs) |

```python
from src.conversation.state import ConversationTracker

def my_scores(text):               # stand-in for a real risk model
    return {"age": 0.3, "occupation": 0.2,
            "location": 0.7 if "Green Line" in text else 0.1,
            "education": 0.6 if "co-op" in text else 0.1}

tracker = ConversationTracker(risk_estimator_fn=my_scores)
for message in ["I take the Green Line to campus.", "My co-op ends in December."]:
    record = tracker.add_turn(message, session_id="demo")
    print(record.turn_number, record.cumulative_scores, record.risk_band)
# education rises from 0.10 to 0.64 over the two turns
```

`TurnRiskRecord` contains `raw_text`. Treat records as sensitive and do not
log them.

### `src.conversation.leakage.BayesianConversationLeakageTracker`

The tracker used by the pipeline. It updates beliefs about each attribute
from one turn's `RiskReport`.

```python
BayesianConversationLeakageTracker(scaler=None)
    .compute_cumulative_leakage(state: ConversationState, turn_risk_report: RiskReport,
                                commit_update: bool = False)
    -> tuple[float, float, dict[AttributeName, float]]   # (cumulative, delta, per-attribute)
```

### `src.conversation.entity_map.DeterministicPseudonymManager`

Replaces explicit identifiers with tokens such as `PERSON_1` that stay the
same throughout a conversation.

```python
DeterministicPseudonymManager(score_threshold: float = 0.45, analyzer=None, referents_only: bool = False)
```

| Method | Returns |
|---|---|
| `pseudonymize_turn(text, state, session_secret=None, blind_index=False)` | `(text, list[PIIEntitySpan], counts)` |
| `restore_pseudonyms(text, state)` | `str` |
| `verify_pseudonym_preservation(original_pseudo_text, rewritten_text, state)` | `(bool, missing_tokens)` |

`blind_index=True` with a `session_secret` stores HMAC keys instead of the
identifiers themselves.

`StreamAliasRestorer(alias_to_original)` restores tokens in streamed output
correctly when a token is split across chunks: call `feed(chunk)` for each
chunk, then `flush()`.

---

## Evaluation

### Held-out attacker: `src.evaluation.attacker.HeldOutPhi4Adversary`

An independent attacker, `microsoft/Phi-4-mini-instruct`, that guesses author
attributes. **Never use it to train, select or tune anything.** Its
independence is what makes results meaningful.

```python
HeldOutPhi4Adversary(model_name="microsoft/Phi-4-mini-instruct", device=None, model=None,
                     tokenizer=None, load_model=False, strict=False, revision=None,
                     trust_remote_code=None)
    .infer_attributes(messages: list[str]) -> dict[AttributeName, str]
```

`mode` is `"model"` or a fallback. Pass `strict=True` to raise an error
instead of falling back, and do not report results unless `mode == "model"`.

`Phi4MiniAttacker` is the older single-attribute interface:
`predict_attribute(text, attribute)` and
`evaluate_success(prediction, ground_truth)`.

### Utility: `src.evaluation.utility` and `src.evaluation.utility_metrics`

```python
check_degeneracy(original_text: str, rewritten_text: str) -> dict
# {'degenerate': bool, 'reason': ..., 'repetition_ratio': ..., 'length_ratio': ..., 'non_alpha_ratio': ...}
```

Catches broken rewrites, such as repeated filler, that similarity scores
miss.

```python
UtilityEvaluator(similarity_model_name="sentence-transformers/all-MiniLM-L6-v2",
                 nli_model_name="cross-encoder/nli-deberta-v3-large",
                 load_models=False, device="cpu")
    .compute_metrics(original_text, rewritten_text) -> dict
    .is_acceptable_utility(metrics, min_cosine=0.82, min_utility=0.6) -> bool

BidirectionalUtilityEvaluator(nli_model_name="cross-encoder/nli-deberta-v3-large",
                              embed_model_name="answerdotai/ModernBERT-base",
                              min_acceptable_entailment=0.6, max_acceptable_contradiction=0.2,
                              device=None, load_models=False)
    .evaluate_pair(original_text, rewritten_text) -> UtilityReport
```

`evaluate_rewrites(pairs, evaluator=None)` aggregates over many
`(original, rewrite)` pairs. `evaluate_held_out_split(...)` and
`compare_held_out_generalization(...)` run over the committed test split.

### Comparative benchmark: `src.evaluation.run`

```python
run_comparative_benchmark(
    split: str = "val",
    methods = ("raw", "presidio", "prompt_baseline", "qlora_sft"),
    input_file: str | None = None,
    output_dir: str = "reports",
    limit: int | None = None,
    include_conversation_aware: bool = False,
    multiturn_input_file: str | None = None,
    use_heavy_models: bool = False,       # True loads real models and fails instead of falling back
    risk_model_id: str | None = None,
    rewriter_model_id: str | None = None,
    adversary_model_id: str | None = None,
) -> dict
```

Command line: `python -m src.evaluation.run --help`. Each method's output
includes attack success rate per attribute, abstention rate, utility metrics
and latency, plus `reportable_as_held_out`.

`compute_method_metrics(records, predictions_by_attr, ground_truth_by_attr,
utility_scores, latencies_ms)` in `src.evaluation.privacy_metrics` computes
the metrics for one method.

### Multi-turn leakage curve: `src.evaluation.multiturn`

```python
run_multiturn_leakage_curve(input_file=None, turn_counts=(1, 2, 4, 8), use_heavy_models=False,
                            output_dir="reports", report_filename="multiturn_leakage_curve.json",
                            adversary=None) -> dict
render_multiturn_curve(payload, output_dir="reports",
                       png_filename="multiturn_leakage_curve.png") -> dict
```

---

## Data

| Function | Purpose |
|---|---|
| `src.data.dataset_pin.pinned_revision()` | The SynthPAI revision every download must use |
| `src.data.splits.load_or_fetch_synthpai(local_path=None)` | Load SynthPAI from disk, or download it at the pinned revision |
| `src.data.splits.create_profile_disjoint_splits(records, output_dir, train_ratio=0.7, val_ratio=0.15, seed=42, ...)` | Split by author profile, never by comment |
| `src.data.promptpai.generate_promptpai(source_split="test", num_rows=..., seed=...)` | Deterministic AI-assistant-style evaluation prompts from synthetic profiles. No network |
| `src.data.promptpai.map_age`, `map_education`, `map_occupation`, `map_location` | Map free-text attributes to the coarse labels |

---

## Shared data types

Pydantic v2 models in `src.contracts.schemas`.

| Type | Key fields |
|---|---|
| `AttributeName` | `AGE`, `LOCATION`, `OCCUPATION`, `EDUCATION` |
| `RiskBand` | Categorical band |
| `RewriteMode` | `ORIGINAL`, `PROMPT_BASELINE`, `BALANCED_SFT`, `STRONG_PRIVACY_SFT` |
| `AttributeRiskDistribution` | `predicted_value`, `calibrated_confidence`, `top2_margin`, `normalized_entropy`, `inferability_risk_score`, `risk_band`, `class_probabilities` |
| `RiskReport` | `attributes`, `overall_risk_score`, `overall_risk_band`, `primary_risk_attribute`, `secondary_risk_attributes`, `cues`, `explicit_pii_counts` |
| `AttributedCue` | `span_text`, `start`, `end`, `attribute`, `importance`, `deletion_risk_drop` |
| `PIIEntitySpan` | `entity_type`, `start`, `end`, `original_surface` (memory only), `pseudonym_token`, `confidence` |
| `UtilityReport` | `semantic_similarity`, `forward_entailment_prob`, `backward_entailment_prob`, `bidirectional_entailment`, `contradiction_prob`, `token_edit_ratio`, `utility_preserved`, `warning_message` |
| `ConversationState` | `conversation_id`, `turn_count`, `entity_map`, `posterior_beliefs`, `risk_history`, `cumulative_leakage_score` |
| `ProtectionResponse` | `original_text`, `protected_text`, `rewrite_mode_used`, `risk_before`, `risk_after`, `utility`, `pseudonyms_applied`, conversation leakage before and after, `latency_ms` |
| `RewriteRequest` | `text`, `conversation_id`, `session_id`, `mode`, `preserve_pseudonyms`, `max_risk` |
| `EvaluationRecord` | One benchmark row: texts, method, ground truth, attacker predictions, utility, latency |

---

## Remote models and the support SDK

### `src.api.remote_models`

Used when the API runs with `IG_MODEL_BACKEND=remote`, calling hosted models
over HTTP. Text is sent to those endpoints.

```python
RemoteRiskModel(url: str, client: httpx.Client | None = None).scores(text) -> dict[str, float]
RemoteRewriter(url: str, client: httpx.Client | None = None).rewrite(text, extra_instruction=None) -> str
```

Both raise `RemoteModelError` when the endpoint cannot give a usable answer.

### `src.sdk.InferenceGuardSupportClient`

A small client for the Business gateway, using only the standard library.

```python
InferenceGuardSupportClient(gateway_base_url="http://127.0.0.1:8000", session_secret=None,
                            privacy_mode="business_support", restore_mode="gateway")
    .openai_client_kwargs(api_key, session_id=None) -> dict   # pass to openai.OpenAI(**kwargs)
    .handle_webhook(ticket_id, customer_message, channel="zendesk", crm_context=None,
                    history=None, model="gpt-4o-mini", upstream_api_key=None, timeout=60) -> dict
```

---

## HTTP API

`uvicorn web.api:app` serves the web UI and these endpoints. Interactive
documentation is at `/docs` while the server runs.

| Method and path | Purpose |
|---|---|
| `GET /health`, `GET /ready`, `GET /status` | Liveness, readiness, active models |
| `POST /analyze` | Risk report for a message |
| `POST /rewrite` | Protected rewrite and before/after comparison |
| `POST /v1/chat/completions` | OpenAI-compatible gateway that protects the whole conversation before forwarding it |
| `POST /v1/support/webhook` | Support-ticket gateway |
| `DELETE /session/{session_id}` | Delete a session's stored state |
| `GET /debug/last_rewrite` | Only when `IG_DEBUG_TRACE=true`. Never enable on a shared server |

`src.api.app:app` is an older second entry point with `/protect`,
`/highlight`, `/telemetry`, `/session/reset` and `/log_session`. The two
behave differently; see
[known limitations](engineering/known-limitations.md).
