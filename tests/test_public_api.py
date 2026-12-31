"""The public API is `import inferenceguard`, and it is a promise.

Before this existed, the only way to reach the library was `import src`. The
distribution is called `inference-guard` on PyPI, the module you typed was
`src`, and the wheel also installed top-level `web`, `scripts` and
`hf_roberta_risk_model`. Three of those four are among the most commonly
squatted top-level names in Python, and when two projects claim the same one
the failure mode is a silent wrong import, not an error.

These tests pin three things:

1. `import inferenceguard` works with nothing installed but pytest, and does
   not drag in torch. A library whose import costs a CUDA context is a library
   people route around.
2. Every name in `__all__` resolves to something that actually exists. The
   lazy loader means a typo in `_EXPORTS` is invisible until a user hits that
   exact attribute, so the mapping is checked statically, without importing the
   heavy modules it points at.
3. The wheel does not ship `web`, `scripts` or `hf_roberta_risk_model`.

See docs/joss/eligibility-audit.md §3.2.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

import inferenceguard

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"

NOT_SHIPPED = ("web", "scripts", "hf_roberta_risk_model")


def test_import_costs_nothing_heavy():
    """`import inferenceguard` must not import torch, pydantic or numpy."""
    probe = (
        "import sys, inferenceguard;"
        "print(','.join(m for m in ('torch','pydantic','numpy','scipy','transformers')"
        " if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    eagerly_imported = result.stdout.strip()
    assert not eagerly_imported, (
        "`import inferenceguard` eagerly imported: "
        f"{eagerly_imported}. Keep the PEP 562 lazy loader; a top-level import "
        "that builds a CUDA context is one people work around."
    )


def test_version_is_consistent_everywhere():
    """One version number, four places that state it."""
    pyproject_version = re.search(
        r'^version\s*=\s*"([^"]+)"', PYPROJECT.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert pyproject_version, "no version in pyproject.toml"

    citation_version = re.search(
        r"^version:\s*(\S+)",
        (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert citation_version, "no version in CITATION.cff"

    src_version = re.search(
        r'^__version__\s*=\s*"([^"]+)"',
        (REPO_ROOT / "src" / "__init__.py").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert src_version, "no __version__ in src/__init__.py"

    stated = {
        "inferenceguard.__version__": inferenceguard.__version__,
        "pyproject.toml": pyproject_version.group(1),
        "CITATION.cff": citation_version.group(1).strip('"'),
        "src/__init__.py": src_version.group(1),
    }
    assert len(set(stated.values())) == 1, f"version numbers disagree: {stated}"


def test_attributes_are_the_canonical_four_in_order():
    """Attribute order is load-bearing: artifacts and tables are positional."""
    assert inferenceguard.ATTRIBUTES == ("age", "location", "occupation", "education")


def test_all_is_sorted_and_matches_exports():
    """__all__ is generated from _EXPORTS, so this catches a hand-edit drifting."""
    expected = ["ATTRIBUTES", "__version__", *sorted(inferenceguard._EXPORTS)]
    assert inferenceguard.__all__ == expected
    assert inferenceguard.__dir__() == sorted(expected)


def test_no_export_shadows_a_dunder():
    assert not [name for name in inferenceguard._EXPORTS if name.startswith("_")]


@pytest.mark.parametrize(
    "public_name", sorted(inferenceguard._EXPORTS), ids=sorted(inferenceguard._EXPORTS)
)
def test_export_target_exists(public_name):
    """Check the mapping statically: a typo must not wait for a user to find it.

    Importing the target would need torch and pydantic, so instead the target
    module is parsed and its top-level definitions are inspected.
    """
    module_path, attribute = inferenceguard._EXPORTS[public_name]
    source_file = REPO_ROOT.joinpath(*module_path.split(".")).with_suffix(".py")
    assert source_file.is_file(), (
        f"inferenceguard.{public_name} points at {module_path}, "
        f"but {source_file.relative_to(REPO_ROOT)} does not exist"
    )

    tree = ast.parse(source_file.read_text(encoding="utf-8"), filename=str(source_file))
    defined = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update(alias.asname or alias.name.split(".")[0] for alias in node.names)

    assert attribute in defined, (
        f"inferenceguard.{public_name} points at {module_path}.{attribute}, "
        f"which is not defined at module scope in "
        f"{source_file.relative_to(REPO_ROOT)}"
    )


def _declared_packages():
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(
        r"^\s*include\s*=\s*\[(.*?)\]", text, re.MULTILINE | re.DOTALL
    )
    assert block, "no packages.find include list in pyproject.toml"
    return re.findall(r'"([^"]+)"', block.group(1))


@pytest.mark.parametrize("package", NOT_SHIPPED)
def test_demo_and_tooling_packages_are_not_shipped(package):
    """A wheel must not claim top-level `web`, `scripts` or a Hub upload dir."""
    declared = _declared_packages()
    assert not any(pattern.rstrip("*") == package for pattern in declared), (
        f"pyproject.toml ships `{package}` as a top-level importable package. "
        "`web` is a demo UI, `scripts` is maintainer tooling and "
        "`hf_roberta_risk_model` is a Hub upload directory. None is library "
        "surface, and `web`/`scripts` collide with any other project that "
        "makes the same mistake. See docs/joss/eligibility-audit.md §3.2."
    )


def test_public_package_is_shipped():
    assert any(p.rstrip("*") == "inferenceguard" for p in _declared_packages()), (
        "`inferenceguard` is the documented public API and must be in the wheel"
    )


def test_console_scripts_point_at_shipped_packages():
    """An entry point into a package we no longer ship is a broken install."""
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(r"\[project\.scripts\](.*?)(?:\n\[|\Z)", text, re.DOTALL)
    assert block, "no [project.scripts] section"

    shipped = {p.rstrip("*") for p in _declared_packages()}
    for name, target in re.findall(r"^(\S+)\s*=\s*\"([^\"]+)\"", block.group(1), re.MULTILINE):
        root = target.split(".")[0]
        assert root in shipped, (
            f"console script `{name}` points at `{target}`, but `{root}` is not "
            f"a shipped package (shipped: {sorted(shipped)}). Installing the "
            "wheel would give a command that cannot import its own entry point."
        )
