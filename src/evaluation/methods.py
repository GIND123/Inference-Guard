"""The built-in rewrite methods, registered rather than hard-coded.

These four are the methods in every published comparison table: raw, Presidio,
prompt-only and fine-tuned. They used to exist only as branches of an `if/elif`
chain inside `run_comparative_benchmark`, which meant they could not be built,
inspected or unit-tested on their own, and a fifth method could not be added
without editing that chain.

Each is now a small class behind `inferenceguard.protocols.RewriteMethod` and a
factory registered under a name. Behaviour is deliberately unchanged, down to
constructing a fresh `ConversationState` per sample, because the published
attack-success numbers were produced by this exact sequence of calls and a
refactor that moves them is a refactor that invalidates them.
`tests/test_rewrite_method_registry.py` asserts the equivalence against a
transcribed copy of the original chain.
"""

from __future__ import annotations

from typing import Any, Optional

from inferenceguard.registry import MethodContext, register


def fresh_state(method_name: str) -> Any:
    """A clean conversation per sample, as the original loop did.

    The original built `ConversationState(conversation_id=f"eval_{method}")`
    inside the per-record loop, so pseudonym assignment never carried from one
    sample to the next. Reusing one state across samples would make token
    numbering depend on corpus order.
    """
    from src.contracts.schemas import ConversationState

    return ConversationState(conversation_id=f"eval_{method_name}")


class _NeedsFreshState:
    """Mixin for built-ins that need a clean `ConversationState` per sample.

    `prepare_sample()` exists for one reason: measurement fidelity. The original
    loop constructed the state *before* starting the latency timer, so the
    published `mean_latency_ms` figures do not include it. Moving that
    construction inside `rewrite()` would quietly add it to three methods of
    four and shift a reported number, which is precisely the kind of drift
    `CONTRIBUTING.md` forbids.

    The harness calls `prepare_sample()` before `t0` when a method offers it.
    It is **not** part of the `RewriteMethod` protocol: a third-party method
    only has to implement `rewrite(text) -> str`, and one that does not offer
    this hook simply does its own setup inside the timed region, which is the
    honest default.
    """

    name: str
    _pending_state: Any = None

    def prepare_sample(self) -> None:
        self._pending_state = fresh_state(self.name)

    def _take_state(self) -> Any:
        state = self._pending_state
        if state is None:
            state = fresh_state(self.name)
        self._pending_state = None
        return state


class _Raw:
    """Return the text untouched. The baseline every other method is measured against."""

    name = "raw"

    def rewrite(self, text: str) -> str:
        return text


class _PseudonymizeOnly(_NeedsFreshState):
    """Replace explicit PII only, leaving every inferential cue in place."""

    name = "presidio"

    def __init__(self, pseudonym_manager: Any) -> None:
        self._pseudonym_manager = pseudonym_manager

    def rewrite(self, text: str) -> str:
        transformed, _, _ = self._pseudonym_manager.pseudonymize_turn(
            text, self._take_state()
        )
        return transformed


class _PseudonymizeThenRewrite(_NeedsFreshState):
    """Pseudonymize, then rewrite with the given mode."""

    def __init__(self, pseudonym_manager: Any, rewriter: Any, mode: Any, name: str) -> None:
        self._pseudonym_manager = pseudonym_manager
        self._rewriter = rewriter
        self._mode = mode
        self.name = name

    def rewrite(self, text: str) -> str:
        state = self._take_state()
        pseudonymized, _, _ = self._pseudonym_manager.pseudonymize_turn(text, state)
        transformed, _ = self._rewriter.protect(pseudonymized, None, state, mode=self._mode)
        return transformed


def _require(context: MethodContext, attribute: str, method_name: str) -> Any:
    value = getattr(context, attribute, None)
    if value is None:
        raise ValueError(
            f"Rewrite method {method_name!r} needs a {attribute} in its "
            f"MethodContext and was given None. Build it with "
            f"MethodContext({attribute}=...)."
        )
    return value


@register(
    "raw",
    label="Raw",
    description="No protection. The baseline every other method is measured against.",
    requires_models=False,
)
def build_raw(context: MethodContext) -> _Raw:
    """No protection at all."""
    return _Raw()


@register(
    "presidio",
    label="Presidio",
    description="Explicit PII pseudonymization only; inferential cues untouched.",
    requires_models=True,
)
def build_presidio(context: MethodContext) -> _PseudonymizeOnly:
    """Explicit-PII baseline."""
    return _PseudonymizeOnly(_require(context, "pseudonym_manager", "presidio"))


@register(
    "prompt_baseline",
    label="Prompt-only",
    description="Pseudonymize, then rewrite with an instruction-only prompt, no fine-tuning.",
    requires_models=True,
)
def build_prompt_baseline(context: MethodContext) -> _PseudonymizeThenRewrite:
    """Prompt-only rewriting."""
    from src.contracts.schemas import RewriteMode

    return _PseudonymizeThenRewrite(
        _require(context, "pseudonym_manager", "prompt_baseline"),
        _require(context, "rewriter", "prompt_baseline"),
        RewriteMode.PROMPT_BASELINE,
        "prompt_baseline",
    )


@register(
    "qlora_sft",
    label="Fine-tuned",
    description="Pseudonymize, then rewrite with the QLoRA fine-tuned adapter.",
    requires_models=True,
)
def build_qlora_sft(context: MethodContext) -> _PseudonymizeThenRewrite:
    """Fine-tuned rewriting."""
    from src.contracts.schemas import RewriteMode

    return _PseudonymizeThenRewrite(
        _require(context, "pseudonym_manager", "qlora_sft"),
        _require(context, "rewriter", "qlora_sft"),
        RewriteMode.BALANCED_SFT,
        "qlora_sft",
    )


#: The methods this repository ships, in the order published tables use them.
BUILT_IN_METHODS = ("raw", "presidio", "prompt_baseline", "qlora_sft")
