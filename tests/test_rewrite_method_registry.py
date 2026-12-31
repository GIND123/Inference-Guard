"""The method registry, and proof that wiring it in did not move any number.

Two jobs here.

**One: the registry behaves.** A name nothing registered must raise, not fall
back to raw text. That fallback is what the registry replaces:

    else:
        transformed = orig_text

sat at the end of the dispatch chain in `run_comparative_benchmark`, so a typo
in `--methods`, or a method whose module failed to import, produced the original
text, which was then attacked, scored and tabulated under the requested method's
label. The resulting row was indistinguishable from a real method that happens
to do nothing, and the project has already published one table where a method
turned out to be no better than raw. That finding has to be earned, not
manufactured by a typo.

**Two: the four built-in methods still do exactly what they did.** The published
attack-success rates came from a specific sequence of calls, so this transcribes
the original `if/elif` chain verbatim and asserts the registry path produces
identical output on the same inputs, with identical calls to the pseudonym
manager and rewriter in identical order. A refactor that changes those numbers
is a refactor that invalidates every artifact in the repository.
"""

from __future__ import annotations

import pytest

from inferenceguard import protocols, registry

pydantic = pytest.importorskip(
    "pydantic", reason="built-in methods construct ConversationState; see tests/README.md"
)

from src.contracts.schemas import ConversationState, RewriteMode  # noqa: E402
from src.evaluation import methods as built_in  # noqa: E402

SAMPLES = (
    "My co-op ends in December and I take the Green Line to campus most mornings.",
    "Call me on 555-0123 after my shift at the hospital.",
    "",
    "   ",
    "Single word",
)


# --------------------------------------------------------------------------
# Fakes. Deliberately not mocks: they record the exact calls, in order, so the
# equivalence test can compare call sequences and not just final strings.
# --------------------------------------------------------------------------


class RecordingPseudonymManager:
    """Stands in for DeterministicPseudonymManager without needing presidio."""

    def __init__(self) -> None:
        self.calls = []

    def pseudonymize_turn(self, text, state, session_secret=None, blind_index=False):
        self.calls.append(("pseudonymize_turn", text, state.conversation_id))
        return (text.replace("555-0123", "[PHONE_1]"), [], {"PHONE_NUMBER": 1})


class RecordingRewriter:
    """Stands in for QwenPrivacyRewriterService without loading weights."""

    def __init__(self) -> None:
        self.calls = []

    def protect(self, pseudonymized_text, risk_report, conversation_state, mode=None):
        self.calls.append(
            (
                "protect",
                pseudonymized_text,
                risk_report,
                getattr(conversation_state, "conversation_id", None),
                mode,
            )
        )
        return (f"<{getattr(mode, 'value', mode)}>{pseudonymized_text}", 1.25)


@pytest.fixture
def context():
    return registry.MethodContext(
        pseudonym_manager=RecordingPseudonymManager(), rewriter=RecordingRewriter()
    )


@pytest.fixture(autouse=True)
def _no_registry_leakage():
    """A test that registers a method must not leak it into the next test."""
    before = set(registry.available())
    yield
    for name in set(registry.available()) - before:
        registry.unregister(name)


# --------------------------------------------------------------------------
# Unknown names fail loudly
# --------------------------------------------------------------------------


def test_unknown_method_raises_instead_of_returning_raw_text():
    with pytest.raises(registry.UnknownMethodError) as excinfo:
        registry.get("qlora_sfp")
    message = str(excinfo.value)
    assert "qlora_sfp" in message
    assert "qlora_sft" in message, "the error should show what is available"


def test_unknown_method_error_is_a_keyerror_subclass():
    """Callers that already catch KeyError keep working."""
    assert issubclass(registry.UnknownMethodError, KeyError)


def test_unknown_method_error_message_is_readable():
    """KeyError repr-quotes its argument; this one must read as prose."""
    error = registry.UnknownMethodError("nope", ("raw",))
    assert str(error).startswith("No rewrite method named 'nope'")


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def test_built_in_four_are_registered_with_their_published_labels():
    assert set(built_in.BUILT_IN_METHODS) <= set(registry.available())
    labels = registry.labels()
    assert labels["raw"] == "Raw"
    assert labels["presidio"] == "Presidio"
    assert labels["prompt_baseline"] == "Prompt-only"
    assert labels["qlora_sft"] == "Fine-tuned"


def test_duplicate_registration_is_refused():
    """Two packages must not silently fight over one name."""

    @registry.register("collide_me")
    def _first(context):
        return built_in._Raw()

    with pytest.raises(registry.DuplicateMethodError) as excinfo:

        @registry.register("collide_me")
        def _second(context):
            return built_in._Raw()

    assert "already registered" in str(excinfo.value)


def test_duplicate_registration_is_allowed_when_explicit():
    @registry.register("replace_me", label="First")
    def _first(context):
        return built_in._Raw()

    @registry.register("replace_me", label="Second", replace=True)
    def _second(context):
        return built_in._Raw()

    assert registry.labels()["replace_me"] == "Second"


def test_a_third_party_method_needs_no_core_edit():
    """The whole point: register, then build, without touching src/evaluation."""

    class ShoutMethod:
        def rewrite(self, text: str) -> str:
            return text.upper()

    @registry.register("shout", label="Shout", description="Uppercase everything.")
    def build_shout(context):
        return ShoutMethod()

    assert "shout" in registry.available()
    assert registry.labels()["shout"] == "Shout"
    assert registry.build("shout").rewrite("quiet") == "QUIET"


def test_factory_returning_the_wrong_shape_fails_at_build_time():
    """Not one sample at a time, deep inside a GPU run."""

    @registry.register("not_a_method")
    def build_broken(context):
        return "I am a string, not a RewriteMethod"

    with pytest.raises(TypeError) as excinfo:
        registry.build("not_a_method")
    assert "RewriteMethod protocol" in str(excinfo.value)
    assert "rewrite" in str(excinfo.value)


def test_methods_needing_a_subsystem_say_so_when_it_is_missing():
    with pytest.raises(ValueError) as excinfo:
        registry.build("presidio", registry.MethodContext())
    assert "pseudonym_manager" in str(excinfo.value)


def test_requires_models_is_declared_honestly():
    assert registry.get("raw").requires_models is False
    for name in ("presidio", "prompt_baseline", "qlora_sft"):
        assert registry.get(name).requires_models is True, name


# --------------------------------------------------------------------------
# Protocol conformance
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", built_in.BUILT_IN_METHODS)
def test_built_ins_satisfy_the_protocol(name, context):
    assert isinstance(registry.build(name, context), protocols.RewriteMethod)


def test_the_real_pseudonym_manager_satisfies_its_protocol():
    """The protocols describe what exists. If they do not, they are fiction."""
    from src.conversation.entity_map import DeterministicPseudonymManager

    assert isinstance(DeterministicPseudonymManager(), protocols.PseudonymManager)


def test_the_real_leakage_tracker_satisfies_its_protocol():
    # Guarded here rather than at module scope: the tracker imports numpy, and
    # everything else in this file runs without it.
    pytest.importorskip("numpy", reason="leakage tracker imports numpy; see tests/README.md")
    from src.conversation.leakage import BayesianConversationLeakageTracker

    assert isinstance(BayesianConversationLeakageTracker(), protocols.LeakageTracker)


# --------------------------------------------------------------------------
# Equivalence with the chain this replaced
# --------------------------------------------------------------------------


def _original_dispatch(method, orig_text, pseudonym_mgr, rewriter):
    """The `if/elif` chain from run_comparative_benchmark, transcribed verbatim.

    Kept as the reference implementation so the refactor is checked against what
    actually produced the published numbers, not against what it was meant to do.
    """
    state = ConversationState(conversation_id=f"eval_{method}")
    if method == "raw":
        transformed = orig_text
    elif method == "presidio":
        transformed, _, _ = pseudonym_mgr.pseudonymize_turn(orig_text, state)
    elif method == "prompt_baseline":
        pseudo, _, _ = pseudonym_mgr.pseudonymize_turn(orig_text, state)
        transformed, _ = rewriter.protect(pseudo, None, state, mode=RewriteMode.PROMPT_BASELINE)
    elif method == "qlora_sft":
        pseudo, _, _ = pseudonym_mgr.pseudonymize_turn(orig_text, state)
        transformed, _ = rewriter.protect(pseudo, None, state, mode=RewriteMode.BALANCED_SFT)
    else:
        transformed = orig_text
    return transformed


@pytest.mark.parametrize("name", built_in.BUILT_IN_METHODS)
@pytest.mark.parametrize("text", SAMPLES, ids=[f"sample{i}" for i in range(len(SAMPLES))])
def test_registry_output_matches_the_original_chain(name, text):
    old_manager, old_rewriter = RecordingPseudonymManager(), RecordingRewriter()
    expected = _original_dispatch(name, text, old_manager, old_rewriter)

    new_manager, new_rewriter = RecordingPseudonymManager(), RecordingRewriter()
    implementation = registry.build(
        name,
        registry.MethodContext(pseudonym_manager=new_manager, rewriter=new_rewriter),
    )
    prepare_sample = getattr(implementation, "prepare_sample", None)
    if prepare_sample is not None:
        prepare_sample()
    actual = implementation.rewrite(text)

    assert actual == expected, f"{name} changed its output for {text!r}"
    assert new_manager.calls == old_manager.calls, f"{name} changed its pseudonymizer calls"
    assert new_rewriter.calls == old_rewriter.calls, f"{name} changed its rewriter calls"


@pytest.mark.parametrize("name", ("presidio", "prompt_baseline", "qlora_sft"))
def test_state_construction_stays_outside_the_timed_region(name, context):
    """Latency fidelity: prepare_sample() exists so mean_latency_ms is comparable.

    The original built ConversationState before starting the timer. If a built-in
    stopped offering the hook, that construction would move inside the measured
    window for three methods of four and shift a published number.
    """
    implementation = registry.build(name, context)
    assert hasattr(implementation, "prepare_sample"), (
        f"{name} no longer offers prepare_sample(), so per-sample "
        "ConversationState construction would be counted in its latency"
    )
    implementation.prepare_sample()
    assert implementation._pending_state is not None
    implementation.rewrite("text")
    assert implementation._pending_state is None, "the prepared state must be consumed"


def test_rewrite_still_works_without_prepare_sample(context):
    """A third-party method that does not offer the hook must still run."""
    implementation = registry.build("presidio", context)
    assert implementation._pending_state is None
    assert implementation.rewrite("hello 555-0123") == "hello [PHONE_1]"


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def test_entry_point_group_name_is_stable():
    """Third-party packages hard-code this string in their pyproject.toml."""
    assert registry.ENTRY_POINT_GROUP == "inferenceguard.rewrite_methods"


def test_a_broken_plugin_is_skipped_and_logged_not_fatal(monkeypatch, caplog):
    """One bad third-party package must not stop the benchmark."""

    class BrokenEntryPoint:
        name = "broken_plugin"
        value = "nonexistent.module:build"
        dist = None

        def load(self):
            raise ImportError("no such module")

    monkeypatch.setattr(registry, "_ENTRY_POINTS_LOADED", False)
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda **kwargs: [BrokenEntryPoint()]
    )

    with caplog.at_level("WARNING"):
        newly = registry.load_entry_points(force=True)

    assert "broken_plugin" not in newly
    assert "broken_plugin" not in registry.available()
    assert "broken_plugin" in caplog.text

    # And it must still raise rather than quietly measure raw text.
    with pytest.raises(registry.UnknownMethodError):
        registry.get("broken_plugin")


def test_a_working_plugin_is_discovered(monkeypatch):
    class Reverser:
        def rewrite(self, text: str) -> str:
            return text[::-1]

    def build_reverser(context):
        """Reverse the text."""
        return Reverser()

    class GoodEntryPoint:
        name = "reverser"
        value = "fake:build_reverser"
        dist = type("Dist", (), {"name": "fake-plugin"})()

        def load(self):
            return build_reverser

    monkeypatch.setattr(registry, "_ENTRY_POINTS_LOADED", False)
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda **kwargs: [GoodEntryPoint()]
    )

    newly = registry.load_entry_points(force=True)

    assert "reverser" in newly
    assert registry.get("reverser").provider == "fake-plugin"
    assert registry.get("reverser").description == "Reverse the text."
    assert registry.build("reverser").rewrite("abc") == "cba"
    registry.clear_entry_point_cache()
