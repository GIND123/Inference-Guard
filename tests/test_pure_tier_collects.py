"""`pytest tests` must never ERROR on a machine with no model stack installed.

tests/README.md promises this in bold, and for most of the project's life it was
true: eighteen modules once failed collection on a machine without torch, and
PR #44 onwards fixed them with `pytest.importorskip` guards.

It stopped being true. On a clean checkout with no optional dependencies:

    $ python3 -m pytest tests -q -o pythonpath=.
    E   ModuleNotFoundError: No module named 'pydantic'
    ERROR tests/test_remote_model_backend.py
    ERROR tests/test_ssn_alias.py
    !!!!!!! Interrupted: 2 errors during collection !!!!!!!
    35 skipped, 2 errors in 0.22s

A collection error is not a skip. It aborts the whole run, so the pure tier,
which needs nothing but pytest, never executed at all. CI never noticed because
CI installs `requirements-ci.txt`, so nothing there is missing.

That is exactly the shape of failure a reviewer or a new contributor hits first,
on the first command they run, and it tells them the test suite is broken when
it is not. So the contract needs a test rather than a paragraph.

This runs `--collect-only` in a subprocess with the optional dependencies made
unimportable, and asserts the collector reports no errors. `--collect-only`
means no test body executes, so this does not recurse into itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Everything in requirements-ci.txt that a module might import at module scope,
# plus the heavy extras no tier is allowed to require ungated.
OPTIONAL_DEPENDENCIES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic_core",
    "numpy",
    "scipy",
    "httpx",
    "cryptography",
    "yaml",
    "presidio_analyzer",
    "presidio_anonymizer",
    "spacy",
    "sklearn",
    "pandas",
    "matplotlib",
    "seaborn",
)

_BLOCKER = '''
import sys

BLOCKED = {blocked!r}


class _BlockOptionalDependencies:
    """Make the optional stack unimportable, the way a clean machine does."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            # ModuleNotFoundError, not a bare ImportError: pytest.importorskip
            # tells "absent" from "present but broken" by the exception type, and
            # only the former is what a clean machine actually produces.
            raise ModuleNotFoundError(
                f"No module named {{fullname!r}} (blocked by test)", name=fullname
            )
        return None


sys.meta_path.insert(0, _BlockOptionalDependencies())

# Anything already imported would shadow the blocker.
for _name in list(sys.modules):
    if _name.split(".")[0] in BLOCKED:
        del sys.modules[_name]
'''


@pytest.fixture(scope="module")
def collect_without_optional_dependencies(tmp_path_factory):
    """Collect the suite in a subprocess where the optional stack cannot import."""
    blocker_dir = tmp_path_factory.mktemp("blocker")
    (blocker_dir / "sitecustomize.py").write_text(
        _BLOCKER.format(blocked=set(OPTIONAL_DEPENDENCIES)), encoding="utf-8"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(blocker_dir), str(REPO_ROOT)])
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("PYTEST_ADDOPTS", None)

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "--collect-only",
            "-q",
            "-o",
            "pythonpath=.",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_no_module_errors_during_collection(collect_without_optional_dependencies):
    """No module may fail to import at collection time. Skipping is fine."""
    result = collect_without_optional_dependencies
    output = result.stdout + result.stderr

    offenders = sorted(
        line.split()[1]
        for line in output.splitlines()
        if line.startswith("ERROR ") and len(line.split()) > 1
    )

    assert not offenders, (
        "These test modules fail collection when the optional dependencies are "
        "absent, which aborts the entire run instead of skipping them:\n  "
        + "\n  ".join(offenders)
        + "\n\nPut a `pytest.importorskip(...)` above the heavy imports, or make "
        "the package __init__ they go through import lazily (PEP 562), as "
        "src/api, src/data and src/rewriter do. See tests/README.md.\n\n"
        f"--- collector output ---\n{output[-4000:]}"
    )


def test_collection_was_not_interrupted(collect_without_optional_dependencies):
    """A clean machine must get a usable run, not `Interrupted`."""
    result = collect_without_optional_dependencies
    output = result.stdout + result.stderr

    assert "Interrupted" not in output, (
        "Collection was interrupted without the optional dependencies, so the "
        "pure tier never ran. tests/README.md promises that nothing should "
        f"error.\n\n--- collector output ---\n{output[-4000:]}"
    )
    # 0 = collected fine, 5 = nothing collected. 2 = interrupted, 1 = failures.
    assert result.returncode in (0, 5), (
        f"`pytest --collect-only` exited {result.returncode} with the optional "
        f"dependencies blocked.\n\n--- collector output ---\n{output[-4000:]}"
    )


def test_pure_tier_is_not_empty(collect_without_optional_dependencies):
    """Guard the guard: if everything skipped, the two tests above prove nothing."""
    result = collect_without_optional_dependencies
    output = result.stdout + result.stderr

    collected = [
        line for line in output.splitlines() if "::" in line and line.startswith("tests/")
    ]
    assert len(collected) >= 50, (
        "Expected the pure tier to still collect a meaningful number of tests "
        f"with the optional stack blocked, got {len(collected)}. If the guards "
        "have been widened until nothing runs, the contract is being met "
        f"vacuously.\n\n--- collector output ---\n{output[-4000:]}"
    )
