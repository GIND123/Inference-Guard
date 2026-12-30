# Reproducing the experimental results

This guide shows how to regenerate each number InferenceGuard reports, from
the artifacts and scripts committed to this repository. It also says plainly
which results **cannot** yet be fully re-derived.

## At a glance

| Result | Committed evidence | Re-derive with | Hardware | Status |
|---|---|---|---|---|
| Profile-disjoint split, 210 / 45 / 45 profiles | `data/manifests/split_manifest.json`, `artifacts/profile_splits.json` | `scripts/check_splits.py` | CPU, seconds | Re-derivable |
| PromptPAI evaluation set, 400 prompts | `data/promptpai/manifest.json` | `src/data/promptpai.py` | CPU, seconds | Re-derivable, checked by hash |
| 90.5% of successful inferences come from indirect cues | none (printed only) | `scripts/dataset_report.py` | CPU, network | Re-derivable |
| Risk classifier: macro ROC-AUC 0.842, F1 0.492, ECE 0.060 | `artifacts/risk_eval/` | `scripts/verify_risk_release.py` | CPU, under a minute after download | Re-derivable |
| Attack success intervals, held-out attacker | `artifacts/heldout/intervals_promptpai_test.json` | `scripts/heldout_intervals.py` | CPU, seconds | Re-derivable from the committed benchmark JSON |
| Attack success rates, held-out attacker | `reports/promptpai/comparative_benchmark_test.json` | `src.evaluation.run` | GPU | **Re-runnable but not re-derivable**: per-sample outputs are not committed |
| Multi-turn leakage curve | `reports/multiturn_leakage_curve.png` | `src.evaluation.run --multiturn` | GPU for model results | Re-runnable |
| Per-stage latency | `artifacts/latency/` | `scripts/benchmark_latency.py` | The hardware you are measuring | Re-runnable; numbers depend on hardware |
| Trained risk model and rewriter adapter | Hub revisions below; `artifacts/rewriter_qlora/training_manifest.json` | `src.risk_model.train`, `src.rewriter.train_sft` | GPU | Retrainable, not bit-identical |

## 1. Environment

The committed results were produced with:

| Component | Version |
|---|---|
| Python | 3.11 (CI uses 3.11; result files record 3.11.14) |
| torch | 2.14.1 |
| transformers | 5.20.1 |
| Other packages | pinned in [`requirements-ci.txt`](../requirements-ci.txt) |

```bash
git clone https://github.com/GIND123/Inference-Guard.git
cd Inference-Guard
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build for GPU steps
pip install -r requirements-ci.txt
pip install -e .
```

The Presidio baseline uses a regex fallback unless Presidio is installed. To
reproduce Presidio rows exactly, install it:

```bash
pip install presidio-analyzer presidio-anonymizer spacy
python -m spacy download en_core_web_lg
```

Run every command below from the repository root.

## 2. Pinned inputs

Every result depends on these exact versions. Do not substitute "latest".

| Input | Identifier | Revision |
|---|---|---|
| Dataset | `RobinSta/SynthPAI` | `b572595f543a51db789caddbb81a9fc4edc6c32f` |
| Risk classifier | `AT707/inferenceguard-modernbert-risk` | `4cecb3c90e84112ce5a5e3ed173060a1ab9609a7` |
| Rewriter adapter | `AT707/inferenceguard-rewriter-v1` | `a84ca5623236ebdc325128e44baa25ec5494d592` |
| Rewriter base model | `Qwen/Qwen2.5-1.5B-Instruct` | recorded in `artifacts/rewriter_qlora/training_manifest.json` |
| Held-out attacker | `microsoft/Phi-4-mini-instruct` | **not recorded** in the committed benchmark (see section 9) |

The dataset revision is defined once, in `src/data/dataset_pin.py`, and in
`configs/models.yaml`. Model revisions are the defaults in
`docker-compose.yml`.

> **Do not use `AT707/InferenceGuard-Roberta-Risk`.** That checkpoint was
> found to be untrained (`artifacts/risk_eval/inferenceguard-roberta-risk_val_2026-11-10.json`).
> It is kept on the Hub only as a record.

## 3. Data and splits

**Check the committed split** (standard library only):

```bash
python scripts/check_splits.py
# OK: .../artifacts/profile_splits.json train/val/test = 210 / 45 / 45, seed 42, no overlap
```

The split is by **author profile**, never by comment, so no author appears in
more than one split. `data/manifests/split_manifest.json` records the profile
IDs, comment counts and a SHA-256 hash for each split file. Check the hashes:

```bash
shasum -a 256 data/splits/*.jsonl      # Linux: sha256sum
```

**Rebuild the split from scratch** (downloads SynthPAI at the pinned
revision):

```bash
python scripts/prepare_data.py          # writes data/raw/synthpai.jsonl; no-op if present
python -m src.data.splits               # regenerates data/splits/ and the manifest
```

The split depends on dataset order as well as the seed (issue #21), which is
why the revision is pinned. `tests/test_dataset_pin.py` guards this.

**Dataset statistics**, including the 90.5% indirect-cue figure:

```bash
python scripts/dataset_report.py        # downloads the pinned revision; prints aggregates only
```

**PromptPAI**, the AI-assistant-style evaluation set built from the synthetic
test-split profiles. It needs no network and runs with the standard library
only:

```bash
python src/data/promptpai.py --source_split test --num_rows 400 \
    --out /tmp/promptpai.jsonl --manifest /tmp/promptpai_manifest.json
# sha256 in the new manifest must equal data/promptpai/manifest.json:
# 5fc4354a38e934954fb07c0d69e2e5fc20ce92ead75bbe33d669f9c1be6d88f9
```

The hash covers the canonical serialisation of the rows, so it can match even
when the file bytes differ. Run the script by path, not with `-m`.

## 4. Risk classifier

Re-measure the released classifier on the 45 validation profiles (1,416
comments). This script deliberately **does not use the product's loading
code**, so it also checks that the product loads the model correctly.

```bash
python scripts/verify_risk_release.py \
    --model-id AT707/inferenceguard-modernbert-risk \
    --revision 4cecb3c90e84112ce5a5e3ed173060a1ab9609a7 \
    --claimed artifacts/risk_eval/inferenceguard-modernbert-risk_val_2026-11-18.json
```

The committed result is
`artifacts/risk_eval/verify_inferenceguard-modernbert-risk_4cecb3c9_val.json`.
It ran on CPU (macOS arm64, torch 2.14.1) in 19 seconds, after download.

| Metric | Training-time claim | Independently measured |
|---|---|---|
| Macro ROC-AUC | 0.840 | **0.842** |
| Macro F1 | 0.499 | **0.492** |
| Macro PR-AUC | 0.470 | 0.477 |

The script compares with a tolerance of 0.005. ROC-AUC matches, but several
F1 and PR-AUC values do not (`all_match: false` in the file). Quote the
**measured** values. Expect small differences on other hardware.

Calibration (macro ECE 0.060, `artifacts/risk_eval/reliability_metrics.json`
and `reliability_diagram.png`) is produced by
`generate_reliability_diagram()` in `src/risk_model/calibrate.py`, given the
model's validation probabilities and labels:

```python
from src.risk_model.calibrate import generate_reliability_diagram
report = generate_reliability_diagram(
    calibrated_probs,     # {"age": [...], "location": [...], ...} on the validation split
    labels,               # matching 0/1 labels
    save_path="artifacts/risk_eval/reliability_diagram.png",
    json_path="artifacts/risk_eval/reliability_metrics.json",
)
```

There is no command-line entry point for this step yet:
`python -m src.risk_model.calibrate` only prints its arguments. The committed
file reports `all_heads_calibrated: false`, so not every head is well
calibrated.

## 5. Held-out attacker benchmark

This is the main privacy result: how often an independent attacker
(`microsoft/Phi-4-mini-instruct`, a different vendor, pretraining and
tokenizer from the rewriter, never used to train or select anything) recovers
each attribute after each method.

### 5a. Intervals from the committed result (CPU, seconds)

```bash
python scripts/heldout_intervals.py reports/promptpai/comparative_benchmark_test.json
```

Expected output: 95% Wilson intervals over 200 attacks per method
(50 prompts × 4 attributes).

| Method | Attack success | 95% interval |
|---|---:|---|
| Raw text | 0.365 | 0.301–0.434 |
| Presidio | 0.360 | 0.297–0.429 |
| Prompt-only rewrite | 0.185 | 0.137–0.245 |
| Fine-tuned rewrite | 0.150 | 0.107–0.206 |

The script also reports which pairs overlap. Raw vs Presidio, and prompt-only
vs fine-tuned, are **not distinguishable** at this sample size.

### 5b. Re-running the benchmark (GPU)

```bash
python -m src.evaluation.run --dataset promptpai --split test --limit 50 \
    --use_heavy_models --matrix_markdown --output_dir reports/promptpai \
    --risk_model_id AT707/inferenceguard-modernbert-risk \
    --rewriter_model_id AT707/inferenceguard-rewriter-v1 \
    --adversary_model_id microsoft/Phi-4-mini-instruct
```

- `--use_heavy_models` makes the run **fail instead of silently falling
  back** to rules. Without it, results are not model results.
- Check `attacker_mode: "model"` and `reportable_as_held_out: true` in the
  output before quoting any number.
- The run loads the risk model, the rewriter, the NLI model and the attacker
  in sequence, freeing memory between stages. It fits on a 16 GB GPU, such
  as a Colab T4.
- Generation is greedy, but GPU kernels are not bit-deterministic. Expect
  rates within the intervals above, not identical values.

### 5c. Utility (meaning preservation)

The same benchmark file reports meaning-preservation metrics for each method.
Read them alongside attack success.

| Method | Mean bidirectional entailment | Mean semantic similarity |
|---|---:|---:|
| Raw text | 1.000 | 1.000 |
| Presidio | 0.703 | 0.996 |
| Prompt-only rewrite | 0.109 | 0.936 |
| Fine-tuned rewrite | 0.013 | 0.954 |

Entailment in both directions is a strict test. A rewrite that deliberately
generalises a detail ("Green Line" to "public transportation") is less
specific than the original, so the original does not follow from it. Low
entailment alongside high similarity may reflect that strictness rather than
lost meaning, **but this has not been checked by hand**. Do not claim that
utility was preserved without a human or task-based evaluation.

### 5d. SynthPAI test-split run

`reports/comparison_matrix_test.md` is a run on SynthPAI test comments
rather than PromptPAI. Raw-text attack success there is 0.005 with 96.5%
abstention: the attacker almost never commits to a guess on these short
comments. So that run cannot show whether any method helps.

## 6. Multi-turn leakage

```bash
python scripts/build_multiturn_benchmark.py # rebuilds data/evaluation/staged_turns_test.jsonl
python -m src.evaluation.run --split test --use_heavy_models --multiturn --matrix_markdown \
    --multiturn_input data/evaluation/staged_turns_test.jsonl
```

This writes the cumulative leakage curve over 1, 2, 4 and 8 turns
(`multiturn_leakage_curve.json` and `.png`). Without `--use_heavy_models`, the
curve is labelled not reportable.

## 7. Latency

```bash
python scripts/benchmark_latency.py --rewriter heuristic --device cpu --runs 5
python scripts/benchmark_latency.py --rewriter qwen3-0.6b --device cpu --runs 3
```

Committed runs (`artifacts/latency/`) used an Apple M4 Pro CPU, 20 messages
of 12–104 words, and 3 measured runs.

| Stage | Median (ms) | 95th percentile (ms) |
|---|---:|---:|
| Explicit PII (regex fallback) | 0.06 | 0.10 |
| Risk model | 25.8 | 37.9 |
| Rewrite, `Qwen/Qwen3-0.6B` base weights | 1,561 | 3,495 |
| Total | 1,617 | 3,571 |

Peak memory was 4,226 MB.

**What these numbers measure.** The run used `Qwen/Qwen3-0.6B` **without the
adapter**, and the ModernBERT backbone with **untrained heads**. That measures
generation cost only, not the served Qwen2.5-1.5B adapter or output quality.
Re-run on your own hardware, and with the served models, before quoting
latency for the product.

## 8. Training the models (GPU)

Retraining reproduces the method, not the exact released weights.

**Risk classifier:**

```bash
python -m src.risk_model.train \
    --train_data data/splits/train.jsonl --val_data data/splits/val.jsonl \
    --output_dir artifacts/risk_model --epochs 3
```

Defaults are `answerdotai/ModernBERT-base`, batch size 16 and learning rate
3e-5. Then check the result with `scripts/verify_risk_release.py` as in
section 4. The notebook `InferenceGuard_modernbert_train_and_host.ipynb` runs
the same training on Colab.

**Rewriter adapter:**

```bash
python scripts/check_prompt_parity.py data/sft/teacher_v2/train.jsonl   # gate: must exit 0
python -m src.rewriter.train_sft --dataset_path data/sft/teacher_v2/train.jsonl
```

The committed `artifacts/rewriter_qlora/training_manifest.json` records the
dataset hash and settings the released adapter was trained with. To rebuild
the training data, see the README section "Build the rewriter SFT set". The
held-out attacker is never used to build or filter it.

## 9. Known gaps

These limit what can be reproduced today. They are listed so that nobody
reports more than the evidence supports.

1. **Per-sample benchmark outputs are not committed.** The attack success
   rates in section 5 can be re-run but not recomputed from committed files.
2. **The attacker revision was not recorded.** A newer
   `microsoft/Phi-4-mini-instruct` revision may give different results.
3. **The held-out result uses 50 templated prompts**, not natural text. It is
   too small to separate fine-tuned from prompt-only rewriting.
4. **Utility has not been validated by people** (section 5c).
5. **Training and serving prompts differ** for the released adapter
   ([known limitations](engineering/known-limitations.md), item 3).
6. **Committed latency is not for the served models** (section 7).
7. **Two runtime entry points** (`web.api` and `src.api.app`) behave
   differently. The benchmark and user studies used `web.api`.
8. **Calibration has no command-line entry point** (section 4), so the
   committed reliability metrics need a short script to regenerate.

## 10. Tests

```bash
pytest tests -q -o pythonpath=.
```

CI runs this on every pull request (`.github/workflows/tests.yml`). Several
tests guard specific past failures in the measurements, such as the untrained
model being served, unpinned downloads changing the split, and the input
length limit. See [tests/README.md](../tests/README.md).

## 11. Licences of data and models

The MIT license in [`LICENSE`](../LICENSE) covers the source code. It does
**not** cover:

- SynthPAI and anything derived from it (`data/splits/`, `data/sft/`,
  `data/dpo/`, `data/promptpai/`, `data/evaluation/staged_turns_*.jsonl`):
  CC-BY-NC-SA-4.0
- `AT707/inferenceguard-modernbert-risk` and `AT707/inferenceguard-rewriter-v1`:
  CC-BY-NC-SA-4.0
- Third-party models (Qwen, ModernBERT, Phi-4-mini, DeBERTa, MiniLM): their
  own licenses

Non-commercial terms apply to that material.
