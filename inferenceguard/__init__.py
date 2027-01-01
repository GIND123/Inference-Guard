"""InferenceGuard: a local-first privacy layer for inferential privacy.

Most privacy tooling redacts what a text *says*: names, emails, card numbers.
InferenceGuard addresses what a text *implies*. Given ordinary prose with no
explicit identifiers, a capable language model can still infer a writer's age
band, location, occupation and education level from incidental cues. On the
SynthPAI annotations, 90.5% of successful attribute inferences come from cues
that are not explicit mentions at all.

This module is the public API. Everything reachable from here is covered by the
project's compatibility promise; anything you reach by importing ``src.*``
directly is internal and may move without a deprecation cycle.

Quickstart
----------

::

    import inferenceguard as ig

    pipeline = ig.InferenceGuardPipeline.from_pretrained(device="cpu")
    result = pipeline.process_turn(
        conversation_id="demo",
        message="My co-op ends in December, and I take the Green Line to campus.",
    )

    print(result.protected_text)
    print(result.risk_before.attributes["location"].inferability_risk_score)
    print(result.risk_after.attributes["location"].inferability_risk_score)

Two properties of that result are deliberate and worth knowing before you build
on it:

* **Explicit and inferential risk are never averaged into one number.** A text
  can be free of explicit PII and still be highly inferable, and collapsing the
  two hides exactly the case this library exists for.
* **Risk is per attribute, and the overall band is the maximum across
  attributes, never the mean.** A text that leaks location badly and nothing
  else is a leak, not an average.

Extending it
------------

The six subsystems `InferenceGuardPipeline` composes are described by
`typing.Protocol`s in :mod:`inferenceguard.protocols`. Nothing has to inherit
from them; an object with the right methods already satisfies the interface.

A new rewriting or redaction method registers itself with
:mod:`inferenceguard.registry`, and a method living in somebody else's package
registers through an entry point, so it can be benchmarked alongside the
built-in four without a pull request here::

    [project.entry-points."inferenceguard.rewrite_methods"]
    my-method = "mypackage.methods:build_my_method"

Imports are resolved lazily (PEP 562), so ``import inferenceguard`` costs
nothing and does not pull in torch. The dependency is imported when you first
touch a name that needs it.
"""

from __future__ import annotations

from typing import Any, Tuple

__version__ = "1.0.0"

#: The attributes InferenceGuard estimates risk for, in the canonical order
#: used by every artifact, report and evaluation table in the project.
ATTRIBUTES: Tuple[str, ...] = ("age", "location", "occupation", "education")

# Public name -> (module path, attribute name). Resolved on first access so that
# importing this package does not import torch, pydantic or numpy.
_EXPORTS = {
    # Orchestration: the one object most callers need.
    "InferenceGuardPipeline": ("src.pipeline.orchestrator", "InferenceGuardPipeline"),
    # Data contracts. These are the types that cross the API boundary.
    "AttributeName": ("src.contracts.schemas", "AttributeName"),
    "AttributeRiskDistribution": ("src.contracts.schemas", "AttributeRiskDistribution"),
    "AttributedCue": ("src.contracts.schemas", "AttributedCue"),
    "ConversationState": ("src.contracts.schemas", "ConversationState"),
    "PIIEntitySpan": ("src.contracts.schemas", "PIIEntitySpan"),
    "ProtectionResponse": ("src.contracts.schemas", "ProtectionResponse"),
    "RewriteMode": ("src.contracts.schemas", "RewriteMode"),
    "RiskBand": ("src.contracts.schemas", "RiskBand"),
    "RiskReport": ("src.contracts.schemas", "RiskReport"),
    "UtilityReport": ("src.contracts.schemas", "UtilityReport"),
    # Risk estimation.
    "CalibratedRiskPredictor": ("src.risk_model.predict", "CalibratedRiskPredictor"),
    # Explicit-PII pseudonymization, consistent across a conversation.
    "DeterministicPseudonymManager": (
        "src.conversation.entity_map",
        "DeterministicPseudonymManager",
    ),
    # Human-facing summaries: bands and cues rather than raw probabilities.
    "Band": ("src.product.risk_bands", "Band"),
    "Cue": ("src.product.risk_bands", "Cue"),
    "RiskSummary": ("src.product.risk_bands", "RiskSummary"),
    "band_for": ("src.product.risk_bands", "band_for"),
    "describe": ("src.product.risk_bands", "describe"),
    "summarize": ("src.product.risk_bands", "summarize"),
    # Privacy reports. `compose` and `render` are too generic for a top-level
    # namespace, so they are exported under explicit names.
    "PrivacyReport": ("src.product.report", "PrivacyReport"),
    "compose_report": ("src.product.report", "compose"),
    "render_report": ("src.product.report", "render"),
    "compare_reports": ("src.product.report", "compare"),
    # Evaluation.
    "compute_method_metrics": ("src.evaluation.privacy_metrics", "compute_method_metrics"),
    # Extension points. These are the interfaces to implement when adding a
    # subsystem, and the registry that lets a third-party package publish a
    # comparable method without editing this repository. See
    # `inferenceguard.protocols` and `inferenceguard.registry`.
    "CueAttributor": ("inferenceguard.protocols", "CueAttributor"),
    "LeakageTracker": ("inferenceguard.protocols", "LeakageTracker"),
    "PseudonymManager": ("inferenceguard.protocols", "PseudonymManager"),
    "RewriteMethod": ("inferenceguard.protocols", "RewriteMethod"),
    "RewriterService": ("inferenceguard.protocols", "RewriterService"),
    "RiskEstimator": ("inferenceguard.protocols", "RiskEstimator"),
    "UtilityEvaluator": ("inferenceguard.protocols", "UtilityEvaluator"),
    "MethodContext": ("inferenceguard.registry", "MethodContext"),
    "MethodSpec": ("inferenceguard.registry", "MethodSpec"),
    "UnknownMethodError": ("inferenceguard.registry", "UnknownMethodError"),
    # Verbs are namespaced: bare `register` and `build` are far too generic for
    # a top-level namespace somebody may star-import.
    "available_rewrite_methods": ("inferenceguard.registry", "available"),
    "build_rewrite_method": ("inferenceguard.registry", "build"),
    "register_rewrite_method": ("inferenceguard.registry", "register"),
    "rewrite_method_labels": ("inferenceguard.registry", "labels"),
}

# Derived from _EXPORTS rather than written out, so the two cannot drift.
# ruff cannot prove a starred unpack contains only strings; the keys of
# _EXPORTS are string literals and test_public_api.py asserts the result.
__all__ = ["ATTRIBUTES", "__version__", *sorted(_EXPORTS)]  # noqa: PLE0604


def __getattr__(name: str) -> Any:
    """Resolve a public name to its implementation on first access (PEP 562)."""
    try:
        module_path, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    from importlib import import_module

    return getattr(import_module(module_path), attribute)


def __dir__() -> list:
    return sorted(__all__)
