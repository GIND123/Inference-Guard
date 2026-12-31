# Changelog

All notable changes to InferenceGuard are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## Unreleased

- `web/api.py` loads the risk model at server startup, or on first use, instead of at import. The module now imports without torch or transformers; with the local backend, a missing dependency stops the server at startup ([#149](https://github.com/GIND123/Inference-Guard/issues/149)).

## 1.0.0 - 2026-12-31

First versioned release. It covers all work merged into `main` from
2026-09-21 to 2026-12-30. Each entry links the pull request it came from.

### Risk estimation, rewriting and models

- Initial vertical slice with a risk model, a rewriter and an evaluation ([#1](https://github.com/GIND123/Inference-Guard/pull/1)).
- Modularized pipeline and fine-tuning ([#28](https://github.com/GIND123/Inference-Guard/pull/28)).
- Qwen rewriter fine-tuning ([#43](https://github.com/GIND123/Inference-Guard/pull/43), [#45](https://github.com/GIND123/Inference-Guard/pull/45)).
- Session 07 architecture update ([#58](https://github.com/GIND123/Inference-Guard/pull/58)).
- Rewriter SFT set rebuilt with a local teacher LLM ([#69](https://github.com/GIND123/Inference-Guard/pull/69)).
- Core evaluation and risk calibration fixes ([#71](https://github.com/GIND123/Inference-Guard/pull/71)).
- Externalized persona banks, position-balanced augmentation and a prompt parity gate ([#78](https://github.com/GIND123/Inference-Guard/pull/78)).
- Teacher SFT, an NLI acceptance judge and a contrastive DPO engine ([#79](https://github.com/GIND123/Inference-Guard/pull/79)).
- ModernBERT training notebook and Hugging Face hosting ([#97](https://github.com/GIND123/Inference-Guard/pull/97)).
- Qwen 4-bit GPU loading fixed; location and age rewrite rules cleaned up ([#102](https://github.com/GIND123/Inference-Guard/pull/102)).
- HMAC blind indexing for session aliases and multi-turn novelty discounting ([#103](https://github.com/GIND123/Inference-Guard/pull/103)).

### Product, API and user interface

- Lean canvas, user-facing risk bands and a synthetic scenario bank ([#18](https://github.com/GIND123/Inference-Guard/pull/18)).
- Risk band edges fitted per attribute from validation data ([#29](https://github.com/GIND123/Inference-Guard/pull/29)).
- Composed privacy report with the honesty rules in code ([#30](https://github.com/GIND123/Inference-Guard/pull/30)).
- Explanatory tooltips for privacy evaluation terms ([#65](https://github.com/GIND123/Inference-Guard/pull/65)); clearer evaluation UI ([#75](https://github.com/GIND123/Inference-Guard/pull/75), [#90](https://github.com/GIND123/Inference-Guard/pull/90)).
- FastAPI dynamic adapter UI, Colab distillation notebook and readiness artifacts ([#81](https://github.com/GIND123/Inference-Guard/pull/81)).
- Hosting and containerization ([#89](https://github.com/GIND123/Inference-Guard/pull/89)).
- Customer support proxy endpoints, privacy modes and a Python SDK ([#104](https://github.com/GIND123/Inference-Guard/pull/104)).
- Live chat workspace, launcher and a 50-persona benchmark ([#105](https://github.com/GIND123/Inference-Guard/pull/105)).
- Web UI redesign ([#112](https://github.com/GIND123/Inference-Guard/pull/112)) and usability fixes from user testing ([#117](https://github.com/GIND123/Inference-Guard/pull/117)).
- Input length shown against what the model can read ([#115](https://github.com/GIND123/Inference-Guard/pull/115)).
- Remote model backend: the API runs on a small instance and calls hosted models ([#127](https://github.com/GIND123/Inference-Guard/pull/127)).
- "Model offline" message in the hosted UI ([#128](https://github.com/GIND123/Inference-Guard/pull/128)).

### Evaluation and reproducibility

- Live-test logging fixed; reproducible split and taxonomy artifacts committed ([#15](https://github.com/GIND123/Inference-Guard/pull/15)).
- Verified model stack and SynthPAI label audit ([#22](https://github.com/GIND123/Inference-Guard/pull/22)).
- Reproducible experiment protocol, validation and aggregation harness ([#38](https://github.com/GIND123/Inference-Guard/pull/38), [#48](https://github.com/GIND123/Inference-Guard/pull/48)).
- Dependency-free checker for the committed profile split ([#54](https://github.com/GIND123/Inference-Guard/pull/54)).
- Held-out attacker, utility guardrail, rewrite transparency, latency measurement and CI ([#56](https://github.com/GIND123/Inference-Guard/pull/56)).
- Measurement provenance, evaluation readiness and production evidence gates ([#59](https://github.com/GIND123/Inference-Guard/pull/59), [#72](https://github.com/GIND123/Inference-Guard/pull/72), [#87](https://github.com/GIND123/Inference-Guard/pull/87), [#94](https://github.com/GIND123/Inference-Guard/pull/94)).
- 53-case span benchmark and generalization verification suite ([#80](https://github.com/GIND123/Inference-Guard/pull/80)).
- Dataset revision pinned and data preparation automated ([#84](https://github.com/GIND123/Inference-Guard/pull/84)).
- The served risk classifier and the multitask ModernBERT scored on held-out data ([#93](https://github.com/GIND123/Inference-Guard/pull/93), [#100](https://github.com/GIND123/Inference-Guard/pull/100)).
- Release evidence reconciliation gate and final release evidence audit ([#101](https://github.com/GIND123/Inference-Guard/pull/101), [#118](https://github.com/GIND123/Inference-Guard/pull/118)).
- Release verification and held-out intervals ([#114](https://github.com/GIND123/Inference-Guard/pull/114)).

### Fixed

- Adapter/base-model drift and torch import creep ([#44](https://github.com/GIND123/Inference-Guard/pull/44)).
- Uncalibrated thresholds renamed honestly; committed records made parseable ([#49](https://github.com/GIND123/Inference-Guard/pull/49), [#52](https://github.com/GIND123/Inference-Guard/pull/52)).
- Tests skip on missing optional dependencies instead of failing collection ([#66](https://github.com/GIND123/Inference-Guard/pull/66)).
- A Python 3.10 API removed so that 3.9 stays supported ([#67](https://github.com/GIND123/Inference-Guard/pull/67)).
- Stale verdict, guard gap and metric scope from the Session 09 stack ([#85](https://github.com/GIND123/Inference-Guard/pull/85)).
- The loader that served a random risk model ([#93](https://github.com/GIND123/Inference-Guard/pull/93)).

### Security

- `.env` ignored and guarded ([#91](https://github.com/GIND123/Inference-Guard/pull/91)).
- Two P0 proxy findings fixed and the debug trace gated ([#113](https://github.com/GIND123/Inference-Guard/pull/113)).
- The debug trace no longer leaks user messages in demo mode ([#120](https://github.com/GIND123/Inference-Guard/pull/120)).

### User research

- External user evaluation logs and per-session result export ([#36](https://github.com/GIND123/Inference-Guard/pull/36), [#42](https://github.com/GIND123/Inference-Guard/pull/42)).
- Session 06 protocol, scenario cards and preliminary user testing results ([#40](https://github.com/GIND123/Inference-Guard/pull/40), [#47](https://github.com/GIND123/Inference-Guard/pull/47), [#50](https://github.com/GIND123/Inference-Guard/pull/50)).
- Terminology comprehension study ([#70](https://github.com/GIND123/Inference-Guard/pull/70)) and evaluation interface usability findings ([#86](https://github.com/GIND123/Inference-Guard/pull/86)).
- Session 11 and 12 user study records and findings ([#98](https://github.com/GIND123/Inference-Guard/pull/98), [#107](https://github.com/GIND123/Inference-Guard/pull/107)).

### Documentation

- Weekly session reports, Sessions 04 to 12 ([#14](https://github.com/GIND123/Inference-Guard/pull/14), [#19](https://github.com/GIND123/Inference-Guard/pull/19), [#26](https://github.com/GIND123/Inference-Guard/pull/26), [#34](https://github.com/GIND123/Inference-Guard/pull/34), [#35](https://github.com/GIND123/Inference-Guard/pull/35), [#39](https://github.com/GIND123/Inference-Guard/pull/39), [#57](https://github.com/GIND123/Inference-Guard/pull/57), [#63](https://github.com/GIND123/Inference-Guard/pull/63), [#64](https://github.com/GIND123/Inference-Guard/pull/64), [#73](https://github.com/GIND123/Inference-Guard/pull/73), [#74](https://github.com/GIND123/Inference-Guard/pull/74), [#83](https://github.com/GIND123/Inference-Guard/pull/83), [#95](https://github.com/GIND123/Inference-Guard/pull/95), [#96](https://github.com/GIND123/Inference-Guard/pull/96), [#110](https://github.com/GIND123/Inference-Guard/pull/110), [#121](https://github.com/GIND123/Inference-Guard/pull/121)).
- Final demo video, demo-day deck and final slides ([#122](https://github.com/GIND123/Inference-Guard/pull/122), [#123](https://github.com/GIND123/Inference-Guard/pull/123), [#124](https://github.com/GIND123/Inference-Guard/pull/124), [#125](https://github.com/GIND123/Inference-Guard/pull/125)).
- README setup steps and live URL fixed ([#126](https://github.com/GIND123/Inference-Guard/pull/126)).
- MIT license, code of conduct, contributing and security policies, issue templates, API and reproducibility docs ([#129](https://github.com/GIND123/Inference-Guard/pull/129)).
- Citation metadata (`CITATION.cff`), this changelog, and `__version__` aligned with `pyproject.toml` at 1.0.0.
