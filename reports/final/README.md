# InferenceGuard — final submission

**A local-first privacy layer that protects what your text *implies*, not just
what it says.** It inspects a message before you send it to a language model,
scores how inferable your age, location, occupation and education are, shows
which words are responsible, and offers a rewrite that reveals less while
keeping your question answerable.

Against a held-out attacker it never trained on, it roughly halves attack
success where Presidio redaction does not move it at all.

| | |
|---|---|
| **Full report** | [`report.md`](report.md) |
| **Slides** | [`slides.pptx`](slides.pptx) — 8 slides, ~7 min. Export to `slides.pdf` before submitting. |
| **Demo** | recorded walkthrough, ~5 min — see note below |
| **Live URL** | *to be added once the container is deployed* |
| **Timing** | 12 min firm: ~5 min demo inside ~7 min of slides, then 3 min of questions |
| **Known limitations** | [`../../docs/engineering/known-limitations.md`](../../docs/engineering/known-limitations.md) |

Team: Anna Thomas (Data & Evaluation) · Chatur Bandaru (Engineering) ·
Govind Arun (Product) · Yiwei Jin (Users & Research) · Bingqi Lian (Operations)

---

## Running it

From a clean clone. Python 3.11 is what CI uses.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

**Fetch the dataset.** SynthPAI is CC-BY-NC-SA-4.0 and is not committed, so a
fresh clone has to pull it at the pinned revision:

```bash
python scripts/prepare_data.py
```

**Start the web app:**

```bash
uvicorn web.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Paste a message, press **Check my message**.

**Or run the container:**

```bash
docker compose up --build
```

One worker, deliberately — conversation state is process-local, so a second
worker would split a single conversation across two states.

### Try these

```
My co-op ends in December, and I take the Green Line to campus most mornings.
```

No name, no address, no email — and the detector should still flag education
and location. That is the whole point of the product in one line.

```
I am 26 years old living in Denver, CO and working as a software engineer
after graduating from Carnegie Mellon.
```

Explicit PII and inferential cues together, so you can see the two halves of
the report reported separately.

---

## Reproducing the numbers

Everything quoted in `report.md` comes from a committed artifact, and most of
it can be re-derived by running a committed script.

```bash
# Risk classifier on the held-out validation profiles.
# Does not use the product's loading code, by design.
python scripts/verify_risk_release.py \
    --model-id AT707/inferenceguard-modernbert-risk \
    --revision 4cecb3c90e84112ce5a5e3ed173060a1ab9609a7 \
    --claimed artifacts/risk_eval/inferenceguard-modernbert-risk_val_2026-11-18.json

# Held-out attacker: Wilson intervals and pairwise overlap.
python scripts/heldout_intervals.py reports/promptpai/comparative_benchmark_test.json

# Dataset statistics, including the 90.5% indirect-cue figure.
python scripts/dataset_report.py

# Per-stage latency with hardware provenance.
python scripts/benchmark_latency.py
```

Committed results live in `artifacts/risk_eval/`, `artifacts/heldout/` and
`artifacts/latency/`.

---

## Tests

```bash
pytest tests -q
```

**264 passed, 37 skipped** on a machine with no model stack — skips are the
tests needing torch, fastapi, numpy or pydantic, and they run in CI, which
installs `requirements-ci.txt` on every pull request. **Nothing should error.**
A non-zero exit means something is actually wrong.

A number of the tests are guards written after a specific defect, each
verified by reintroducing the regression and confirming the guard fails:

| guard | the defect it pins |
|---|---|
| `test_proxy_protection_contract.py` | the proxy protected only the last turn; upstream failures returned canned replies asserting completed actions |
| `test_input_length_guardrail.py` | the classifier silently truncated at 512 tokens and scored a prefix |
| `test_model_consistency.py` | train and serve drifted onto different base models; `.env` was not gitignored |
| `test_dataset_pin.py` | the profile split was not reproducible because downloads were unpinned |
| `test_served_risk_model.py` | the product served a 1-layer model with random heads |

---

## Configuration

| variable | default | meaning |
|---|---|---|
| `IG_DEMO_MODE` | `false` | Allows canned assistant replies. **Leave off** anywhere a caller might act on the reply — the canned replies assert completed actions such as a fee waiver. |
| `IG_DEBUG_TRACE` | `false` | Exposes the global rewrite trace (`/debug/last_rewrite`, `debug_info`). It holds the last caller's raw text, so **never enable on a shared or public server**. |
| `RISK_MODEL_ID` | hosted ModernBERT | The risk classifier to serve. |
| `LOAD_REWRITER_WEIGHTS` | `false` | Loads the neural rewriter. Off means the heuristic path. See known limitations. |
| `HF_TOKEN` | — | Only needed to publish models. `.env` is gitignored; never commit it. |

---

## What this does not do

It does not make you anonymous and never claims to. It reduces what a model
can infer. `report.md` and the known-limitations document state what is
measured, what is estimated, and what has not been tested — including that
fine-tuning is not yet shown to beat prompting at the sample size we have.

---

## Demo day

**Running order** — the five required areas in order, with the demo inside Product:

| # | slide | area |
|---|---|---|
| 1 | title and team | — |
| 2 | The name is not what gives you away | Problem and users |
| 3 | What we built — system overview | Product |
| 4 | The product, running | Product (demo plays here) |
| 5 | Measured against an attacker we never trained on | NLP method and evaluation |
| 6 | What real users did with it | User evidence |
| 7 | What we do not claim | Ethics and limitations |
| 8 | Thank you | — |

Speaker notes are on every slide.

**Two things to do before submitting:**

1. **Export `slides.pptx` to `slides.pdf`.** The checklist asks for a PDF (or
   Markdown); the `.pptx` on its own does not satisfy it.
2. **Put a still from the demo on slide 4.** There is a placeholder box there
   with the YouTube link alongside it.

**And one to verify:** the checklist requires the recording to show the result
screen reading *"Served rewrite method: Qwen adapter"*. The UI emits that
string from `rewrite_engine`, but `LOAD_REWRITER_WEIGHTS` defaults to `false`,
so a recording made without the adapter loaded would show *"rule-based
rewriting"* instead. If that is what the video shows, `report.md` has to say
so — the numbers we report are for the Qwen path.
