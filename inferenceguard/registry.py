"""A registry of comparable rewriting and redaction methods.

Before this, adding a method to the benchmark meant editing
`src/evaluation/run.py` in three places: the `if/elif` dispatch chain, the
`row_labels` map and the argparse default. `CONTRIBUTING.md` said so outright:

    "Register it as a method in ``run_comparative_benchmark``"

So every new method was a core-file edit, every pair of new methods was a merge
conflict, and nobody outside this repository could add one at all. JOSS asks
that software be "designed for maintainable extension"; a project you have to
modify in order to extend is the opposite of that.

A method now registers itself, and a method in *someone else's package*
registers itself too, through an entry point:

    [project.entry-points."inferenceguard.rewrite_methods"]
    my-method = "mypackage.methods:build_my_method"

`load_entry_points()` discovers those at benchmark time. A third party can
publish a method, have it appear in our comparison table, and never open a pull
request here.

The silent failure this replaces
--------------------------------

The dispatch chain ended:

    else:
        transformed = orig_text

so an unrecognised method name, a typo in ``--methods``, a method whose module
failed to import, produced *raw text* and was then measured and tabulated as
though it were a protection. Its attack success rate came out identical to the
raw baseline, which is indistinguishable from a real method that does nothing.
`get()` raises `UnknownMethodError` instead, listing what is available.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from inferenceguard.protocols import RewriteMethod, describe_protocol

logger = logging.getLogger(__name__)

#: Entry-point group third-party packages publish methods under.
ENTRY_POINT_GROUP = "inferenceguard.rewrite_methods"

__all__ = [
    "ENTRY_POINT_GROUP",
    "DuplicateMethodError",
    "MethodContext",
    "MethodSpec",
    "UnknownMethodError",
    "available",
    "build",
    "clear_entry_point_cache",
    "get",
    "labels",
    "load_entry_points",
    "register",
    "unregister",
]


class UnknownMethodError(KeyError):
    """A method name that nothing has registered."""

    def __init__(self, name: str, known: Tuple[str, ...]) -> None:
        self.name = name
        self.known = known
        super().__init__(
            f"No rewrite method named {name!r}. Registered: "
            f"{', '.join(known) if known else '(none)'}. "
            f"Third-party methods are discovered from the "
            f"{ENTRY_POINT_GROUP!r} entry-point group; call "
            f"inferenceguard.registry.load_entry_points() if the providing "
            f"package was installed after this process started."
        )

    def __str__(self) -> str:  # KeyError repr-quotes its args otherwise
        return self.args[0]


class DuplicateMethodError(ValueError):
    """Two registrations claimed the same name."""


@dataclass(frozen=True)
class MethodContext:
    """What a method factory is handed when the harness builds it.

    Methods are built once per benchmark run and then called per sample, so
    anything expensive (a loaded rewriter, a pseudonym manager) is constructed
    by the harness and passed in here rather than per call.

    `extras` carries harness-specific values without forcing every factory to
    grow a parameter when one method needs something new.
    """

    pseudonym_manager: Optional[Any] = None
    rewriter: Optional[Any] = None
    risk_estimator: Optional[Any] = None
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodSpec:
    """A registered method: how to build it, and how to report it."""

    name: str
    factory: Callable[[MethodContext], RewriteMethod]
    label: str
    description: str = ""
    #: True if building or running this needs model weights or network access.
    #: The harness uses it to decide what can run in a no-download test.
    requires_models: bool = False
    #: Where it came from: "built-in", or the distribution that provided it.
    provider: str = "built-in"


_REGISTRY: Dict[str, MethodSpec] = {}
_ENTRY_POINTS_LOADED = False


def register(
    name: str,
    *,
    label: Optional[str] = None,
    description: str = "",
    requires_models: bool = False,
    provider: str = "built-in",
    replace: bool = False,
) -> Callable[[Callable[[MethodContext], RewriteMethod]], Callable[[MethodContext], RewriteMethod]]:
    """Decorate a factory to register it under `name`.

        @register("lowercase", label="Lowercase")
        def build_lowercase(context):
            return _Lowercase()

    The factory takes a `MethodContext` and returns something satisfying
    `RewriteMethod`. It is called once per benchmark run, not once per sample.

    Registering an existing name raises `DuplicateMethodError` unless
    `replace=True`. Silently overwriting would mean two installed packages could
    fight over a name and the loser's results would be reported under the
    winner's label.
    """

    def decorator(
        factory: Callable[[MethodContext], RewriteMethod],
    ) -> Callable[[MethodContext], RewriteMethod]:
        spec = MethodSpec(
            name=name,
            factory=factory,
            label=label or name.replace("_", " ").title(),
            description=description or (factory.__doc__ or "").strip().split("\n")[0],
            requires_models=requires_models,
            provider=provider,
        )
        if name in _REGISTRY and not replace:
            existing = _REGISTRY[name]
            raise DuplicateMethodError(
                f"Rewrite method {name!r} is already registered by "
                f"{existing.provider!r}. Pass replace=True to override it "
                f"deliberately, or pick a different name. Reporting two "
                f"different transformations under one label would make the "
                f"comparison table silently wrong."
            )
        _REGISTRY[name] = spec
        return factory

    return decorator


def unregister(name: str) -> None:
    """Remove a registration. Mainly for tests, which must not leak state."""
    _REGISTRY.pop(name, None)


def get(name: str) -> MethodSpec:
    """Return the spec for `name`, or raise `UnknownMethodError`.

    Entry points are loaded on first lookup, so a method published by another
    installed package resolves without the caller having to know it exists.
    """
    load_entry_points()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownMethodError(name, available()) from None


def build(name: str, context: Optional[MethodContext] = None) -> RewriteMethod:
    """Build the method registered as `name`.

    Raises `TypeError` if the factory returns something without a `rewrite`
    method, rather than letting the harness discover that one sample at a time.
    """
    spec = get(name)
    method = spec.factory(context or MethodContext())
    if not isinstance(method, RewriteMethod):
        raise TypeError(
            f"The factory for rewrite method {name!r} (provided by "
            f"{spec.provider!r}) returned {type(method).__name__}, which does "
            f"not satisfy the RewriteMethod protocol. Required: "
            f"{', '.join(describe_protocol(RewriteMethod))}."
        )
    return method


def available() -> Tuple[str, ...]:
    """Every registered method name, sorted."""
    return tuple(sorted(_REGISTRY))


def labels() -> Dict[str, str]:
    """Method name to display label, for report tables."""
    return {name: spec.label for name, spec in sorted(_REGISTRY.items())}


def clear_entry_point_cache() -> None:
    """Allow `load_entry_points()` to run again. For tests."""
    global _ENTRY_POINTS_LOADED
    _ENTRY_POINTS_LOADED = False


def load_entry_points(force: bool = False) -> Tuple[str, ...]:
    """Discover third-party methods from the entry-point group.

    A plugin that fails to import is logged and skipped, never fatal: one broken
    third-party package must not stop the benchmark from running the methods
    that do work. The failure is visible in the log, and the method stays
    absent, so asking for it by name still raises rather than quietly measuring
    raw text.

    Returns the names newly registered by this call.
    """
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED and not force:
        return ()
    _ENTRY_POINTS_LOADED = True

    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover - Python < 3.8 only
        return ()

    try:
        found = entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:  # pragma: no cover - Python 3.9 returns a dict
        found = entry_points().get(ENTRY_POINT_GROUP, [])

    newly_registered = []
    for entry_point in found:
        if entry_point.name in _REGISTRY:
            continue
        try:
            factory = entry_point.load()
        except Exception as exc:  # noqa: BLE001 - a bad plugin must not be fatal
            logger.warning(
                "Could not load rewrite method %r from entry point %r: %s. "
                "It will not appear in the comparison, and asking for it by "
                "name will raise rather than silently measure raw text.",
                entry_point.name,
                getattr(entry_point, "value", "?"),
                exc,
            )
            continue

        provider = getattr(getattr(entry_point, "dist", None), "name", None) or "entry-point"
        register(
            entry_point.name,
            label=entry_point.name.replace("_", " ").title(),
            description=(getattr(factory, "__doc__", "") or "").strip().split("\n")[0],
            requires_models=bool(getattr(factory, "requires_models", False)),
            provider=provider,
            replace=True,
        )(factory)
        newly_registered.append(entry_point.name)

    return tuple(newly_registered)
