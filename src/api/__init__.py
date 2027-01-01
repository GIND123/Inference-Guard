# src/api/__init__.py
"""API and UI integration package.

`ui_helpers` imports pydantic at module scope, so re-exporting it eagerly here
made `import src.api.anything` require pydantic, including `remote_models`,
whose whole purpose is to let the API run on a small instance without the local
model stack. It imports nothing heavier than httpx, and
`tests/test_remote_model_backend.py` guards on httpx accordingly, but the guard
could not help: the failure happened in this file, one frame above the import
the test was guarding, and aborted collection of the whole run.

Same PEP 562 treatment as `src/data/__init__.py` and `src/rewriter/__init__.py`.
The public API is unchanged: `from src.api import PrivacySafeTelemetryLogger`
still works and still imports pydantic, just not until something asks for it.
"""

from typing import Any

_LAZY = frozenset(
    {
        "PrivacySafeTelemetryLogger",
        "SafeTelemetryEvent",
        "render_highlighted_html_from_offsets",
    }
)

__all__ = [
    "PrivacySafeTelemetryLogger",
    "SafeTelemetryEvent",
    "render_highlighted_html_from_offsets",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from src.api import ui_helpers

        return getattr(ui_helpers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
