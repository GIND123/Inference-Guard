# Running the tests

```bash
pytest tests -q          # everything the machine can run
pytest tests -q --run-slow   # adds the tests that download real models
```

On a machine with no model stack installed that gives roughly:

```
303 passed, 41 skipped
```

Skipped is the expected result there, not a problem. **Nothing should error**,
and `tests/test_pure_tier_collects.py` enforces that rather than trusting it.

## Three tiers

| tier | needs | how it is marked |
|---|---|---|
| **pure** | nothing beyond pytest | no marker — always runs |
| **optional-dependency** | `torch`, `fastapi`, `numpy`, `scipy`, `pydantic`, `httpx`, `yaml` | `pytest.importorskip(...)` at the top of the module |
| **slow** | downloads real model weights, sometimes a GPU | `@pytest.mark.slow`, skipped unless `--run-slow` |

CI installs `requirements-ci.txt`, so the first two tiers all run there on every
pull request. The slow tier does not run in CI at all.

## Why the import guards exist

A test module that imports `torch` at the top used to **fail collection** on a
machine without torch. Eighteen modules did, so `pytest tests` reported
`18 errors` and exited non-zero before running anything.

That is worse than it sounds. Collection errors are indistinguishable at a
glance from genuine failures, so a real failing test hides among them, which
is exactly how a broken JSON file reached `main` in PR #50 with its guard test
already failing. Making the optional-dependency tier skip cleanly means a
non-zero exit now means something is actually wrong.

Worse still, a collection error **aborts the run**. It is not a skip. By
December 2026 eight modules had regressed and `pytest tests` reported
`35 skipped, 2 errors` and `Interrupted` on a clean checkout, so the 303
passing pure-tier tests never executed at all. CI never saw it, because CI
installs `requirements-ci.txt` and nothing is missing there.

Two of the eight were not even missing a guard of their own:
`tests/test_remote_model_backend.py` correctly guarded on `httpx`, but the
import blew up one frame higher, in `src/api/__init__.py`, which eagerly
re-exported a pydantic-importing module. A guard cannot protect an import that
fails above it, so the package `__init__` was made lazy (PEP 562) instead, as
`src/data` and `src/rewriter` already were.

`tests/test_pure_tier_collects.py` now runs `--collect-only` in a subprocess
with the whole optional stack made unimportable, and fails if any module errors
or the run is interrupted. It also asserts the pure tier still collects at least
50 tests, so the contract cannot be met by widening guards until nothing runs.

It also lets anyone run the suite before pushing. Only the Colab environment
has the full stack; whoever is working on the UI, the data layer or the
evaluation harness should not need a multi-gigabyte install to check they have
not broken something.

## Adding a test that needs a heavy dependency

Put the guard above the heavy imports, not merely above the `src.` ones — the
third-party import is usually what fails first:

```python
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="needs optional torch; see tests/README.md")

import torch
from src.risk_model.model import ModernBertRiskClassifier
```

If the dependency is only needed by one test rather than the whole module, use
`pytest.importorskip` inside that test instead, so the rest of the file keeps
running.

For a test that downloads weights or wants a GPU, mark it `@pytest.mark.slow`
rather than guarding the import — it is not about what is installed, it is
about what the test costs to run.
