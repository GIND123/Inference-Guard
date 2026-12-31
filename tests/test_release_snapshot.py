from __future__ import annotations

from pathlib import Path

import pytest

# Guard above the heavy imports so this reports as skipped rather than
# failing collection on a machine without the stack. See tests/README.md.
pytest.importorskip("yaml", reason="needs optional PyYAML; see tests/README.md")

import yaml  # noqa: E402

from scripts.check_release_evidence import (  # noqa: E402
    check_release_evidence,
)
from scripts.check_release_snapshot import (  # noqa: E402
    compare_release_snapshot,
)

from tests.test_release_evidence import (  # noqa: E402
    make_fixture,
    write_json,
)


def write_config(
    path: Path,
    config,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_matching_snapshot_passes(
    tmp_path,
):
    fx = make_fixture(tmp_path)

    config_path = (
        tmp_path
        / "configs/final.yaml"
    )

    write_config(
        config_path,
        fx["config"],
    )

    fresh = check_release_evidence(
        fx["config"],
        root=tmp_path,
    )

    snapshot_path = (
        tmp_path
        / "artifacts/final.json"
    )

    write_json(
        snapshot_path,
        fresh,
    )

    result = compare_release_snapshot(
        config_path=Path(
            "configs/final.yaml"
        ),
        snapshot_path=Path(
            "artifacts/final.json"
        ),
        root=tmp_path,
    )

    assert (
        result["status"]
        == "MATCH"
    )


def test_stale_snapshot_blocks(
    tmp_path,
):
    fx = make_fixture(tmp_path)

    config_path = (
        tmp_path
        / "configs/final.yaml"
    )

    write_config(
        config_path,
        fx["config"],
    )

    stale = check_release_evidence(
        fx["config"],
        root=tmp_path,
    )

    stale[
        "overall_status"
    ] = "BLOCKED"

    snapshot_path = (
        tmp_path
        / "artifacts/final.json"
    )

    write_json(
        snapshot_path,
        stale,
    )

    result = compare_release_snapshot(
        config_path=Path(
            "configs/final.yaml"
        ),
        snapshot_path=Path(
            "artifacts/final.json"
        ),
        root=tmp_path,
    )

    assert (
        result["status"]
        == "STALE"
    )


def test_missing_snapshot_blocks(
    tmp_path,
):
    fx = make_fixture(tmp_path)

    config_path = (
        tmp_path
        / "configs/final.yaml"
    )

    write_config(
        config_path,
        fx["config"],
    )

    result = compare_release_snapshot(
        config_path=Path(
            "configs/final.yaml"
        ),
        snapshot_path=Path(
            "artifacts/missing.json"
        ),
        root=tmp_path,
    )

    assert (
        result["status"]
        == "STALE"
    )
