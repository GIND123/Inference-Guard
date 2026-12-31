"""Structural interfaces for the seams InferenceGuard can be extended at.

`InferenceGuardPipeline` has always taken its six subsystems by injection, which
is the hard part of being extensible and was already right. What was missing was
any statement of *what shape* those six things are. Every parameter was typed
`Optional[Any]`:

    def __init__(self, pseudonym_manager: Optional[Any] = None,
                 risk_estimator: Optional[Any] = None, ...)

so a contributor wanting to swap one had to read the default implementation and
infer the contract from it. There were no Protocols and no abstract base classes
anywhere in `src/`.

These are `typing.Protocol`s, not base classes, deliberately. Nothing has to
inherit from anything: an object that has the right methods already satisfies
the interface, including objects written before this file existed. That keeps
the existing implementations untouched and lets a third-party class satisfy the
contract without taking a dependency on us.

Each protocol below documents the contract its implementers must honour, not
just the type signature. Two invariants run through all of them and are not
negotiable, because the project's published results depend on them:

* **Explicit and inferential risk are reported separately and never averaged.**
* **The overall risk band is the maximum across attributes, never the mean.**

They are `runtime_checkable`, so `isinstance(obj, RewriterService)` works. Be
aware that this only checks that the methods *exist*; it cannot check their
signatures or their semantics. Use it for a friendly error message, not as a
correctness guarantee.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

if TYPE_CHECKING:  # pragma: no cover - heavy deps, type-checking only
    from src.contracts.schemas import (
        AttributedCue,
        AttributeName,
        ConversationState,
        PIIEntitySpan,
        RiskReport,
        UtilityReport,
    )

__all__ = [
    "CueAttributor",
    "LeakageTracker",
    "PseudonymManager",
    "RewriteMethod",
    "RewriterService",
    "RiskEstimator",
    "UtilityEvaluator",
    "describe_protocol",
]


@runtime_checkable
class PseudonymManager(Protocol):
    """Replaces explicit PII with tokens that stay stable across a conversation.

    This is the explicit layer, and it is the *only* layer allowed to claim it
    removed something. A pseudonym manager must not make inferential claims: a
    text it has fully processed can still be highly inferable, which is the case
    the rest of the library exists for.

    Implementations must be deterministic within a conversation. The same
    surface form appearing in turn 1 and turn 7 must map to the same token, or
    downstream leakage tracking counts one referent as two.
    """

    def pseudonymize_turn(
        self,
        text: str,
        state: "ConversationState",
        session_secret: Optional[str] = None,
        blind_index: bool = False,
    ) -> Tuple[str, List["PIIEntitySpan"], Dict[str, int]]:
        """Return the pseudonymized text, the spans replaced, and counts by type.

        The counts are per entity type and feed the explicit half of the report.
        They must never be merged into an inferential risk score.
        """
        ...


@runtime_checkable
class CueAttributor(Protocol):
    """Explains *which spans* drove an attribute's risk.

    Attribution is what makes a risk score actionable: "0.78 for location" is
    not something a user can act on, "0.78, because of 'Green Line'" is. An
    attributor that cannot explain a score should return an empty list rather
    than invent spans.
    """

    def extract_cues(
        self,
        text: str,
        target_attributes: List["AttributeName"],
        top_k_per_attribute: int = 3,
    ) -> List["AttributedCue"]:
        """Return the highest-salience spans for each requested attribute."""
        ...


@runtime_checkable
class RiskEstimator(Protocol):
    """Estimates how inferable each attribute is from a text.

    The output is a calibrated probability per attribute, not a binary verdict.
    That distinction is the point: a detector answers "is there PII here", an
    estimator answers "how far could an attacker narrow this person down", and
    only the second is meaningful for text with no explicit identifiers.

    Implementations must report per-attribute scores. A single scalar "privacy
    score" is not an acceptable substitute, and one computed as a mean across
    attributes actively hides the single-attribute leaks that matter most.
    """

    def predict_with_cues(
        self,
        text: str,
        attributor: Optional[CueAttributor] = None,
        explicit_pii_counts: Optional[Dict[str, int]] = None,
    ) -> "RiskReport":
        """Score every attribute, attaching cues when an attributor is supplied.

        `explicit_pii_counts` is carried through to the report's explicit
        section. It must not be folded into the inferential scores.
        """
        ...


@runtime_checkable
class RewriterService(Protocol):
    """Produces a lower-risk version of a text while preserving its intent.

    A rewriter is judged on two axes at once and must not trade one away
    silently. Returning a heavily redacted stub scores well on privacy and is
    useless; returning the input unchanged preserves intent perfectly and
    protects nothing.

    Implementations must never return the input unchanged while reporting that
    they rewrote it. If a rewrite cannot be produced, say so, so the caller can
    label the output as unprotected rather than present a pass-through as a
    protection.
    """

    def protect(
        self,
        pseudonymized_text: str,
        risk_report: Optional["RiskReport"],
        conversation_state: Optional["ConversationState"],
        mode: Any = None,
    ) -> Tuple[str, float]:
        """Return the protected text and the latency in milliseconds."""
        ...


@runtime_checkable
class UtilityEvaluator(Protocol):
    """Measures what a rewrite cost in meaning.

    Utility is a guardrail, not a headline. Its job is to catch the degenerate
    win where privacy improved because the text stopped saying anything.
    """

    def evaluate_pair(self, original_text: str, rewritten_text: str) -> "UtilityReport":
        """Compare an original and its rewrite for preserved meaning."""
        ...


@runtime_checkable
class LeakageTracker(Protocol):
    """Accumulates risk across the turns of a conversation.

    Single-turn scoring misses the case this project cares most about: a
    sequence of individually harmless messages that together identify someone.
    A tracker must be able to answer a hypothetical, scoring a candidate turn
    without committing it, so a caller can show the user what a message *would*
    cost before it is sent.
    """

    def compute_cumulative_leakage(
        self,
        state: "ConversationState",
        turn_risk_report: "RiskReport",
        commit_update: bool = False,
    ) -> Tuple[float, float, Dict["AttributeName", float]]:
        """Return cumulative leakage, the marginal delta, and per-attribute risk.

        With `commit_update=False` this must leave `state` untouched, so the
        same turn can be scored repeatedly without inflating the total.
        """
        ...


@runtime_checkable
class RewriteMethod(Protocol):
    """A comparable transformation, for the evaluation harness.

    This is the small interface `CONTRIBUTING.md` has always described as
    "a `rewrite(text) -> str` style interface". It is what a new redaction or
    rewriting method implements to be benchmarked alongside the existing ones.

    A method is a pure text transformation: given a string, return a string.
    Everything it needs beyond that (a pseudonym manager, a loaded rewriter) is
    handed to its factory when it is built, so the method itself stays trivially
    testable without downloading a model.
    """

    def rewrite(self, text: str) -> str:
        """Transform one text.

        Must be callable without network access when the method registered with
        `requires_models=False`.
        """
        ...


def describe_protocol(protocol: type) -> Sequence[str]:
    """Return the method names a protocol requires. Useful in error messages.

    `__protocol_attrs__` only exists on Python 3.12+, so fall back to walking
    the MRO rather than reaching into `typing`'s private helpers.
    """
    declared = getattr(protocol, "__protocol_attrs__", None)
    if declared:
        return tuple(sorted(declared))

    names = set()
    for base in protocol.__mro__:
        if base.__name__ in {"Protocol", "Generic", "object"}:
            continue
        names.update(name for name in getattr(base, "__annotations__", {}) if not name.startswith("_"))
        names.update(name for name in vars(base) if not name.startswith("_"))
    return tuple(sorted(names))
