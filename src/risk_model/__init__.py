"""InferenceGuard risk modeling and calibration package.

`calibrate`, `model`, `predict` and `roberta_model` all import numpy and torch
at module scope, so re-exporting them eagerly here made
`import src.risk_model.anything` require the whole model stack, including
`attribution`, which a caller may want for its heuristic fallback path alone.

That turned a guarded test into a collection error. `tests/test_attribution.py`
correctly calls `pytest.importorskip("pydantic")` and then imports
`src.risk_model.attribution`; on a machine with pydantic but without numpy, the
failure happened here, one frame above the import the guard was protecting, and
aborted collection of the entire run.

Same PEP 562 treatment as `src/data/__init__.py`, `src/rewriter/__init__.py`
and `src/api/__init__.py`. The public API is unchanged: `from src.risk_model
import CalibratedRiskPredictor` still works and still imports torch, just not
until something asks for it.
"""

from typing import Any

_LAZY = {
    "AttributeTemperatureScaler": "calibrate",
    "ModernBertRiskClassifier": "model",
    "MultiTaskModernBERTRiskModel": "model",
    "load_risk_classifier": "model",
    "CalibratedRiskPredictor": "predict",
    "RobertaRiskClassifier": "roberta_model",
    "RobertaRiskConfig": "roberta_model",
}

__all__ = [
    "AttributeTemperatureScaler",
    "CalibratedRiskPredictor",
    "ModernBertRiskClassifier",
    "MultiTaskModernBERTRiskModel",
    "RobertaRiskClassifier",
    "RobertaRiskConfig",
    "load_risk_classifier",
]


def __getattr__(name: str) -> Any:
    submodule = _LAZY.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(f"src.risk_model.{submodule}"), name)


def __dir__() -> list:
    return sorted(__all__)
