from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

try:
    from scripts.check_release_evidence import (
        check_release_evidence,
        load_yaml,
        resolve,
    )
except ModuleNotFoundError:
    from check_release_evidence import (
        check_release_evidence,
        load_yaml,
        resolve,
    )


def load_json(
    path: Path,
) -> Dict[str, Any]:
    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"{path} must contain a JSON object"
        )

    return data


def compare_release_snapshot(
    *,
    config_path: Path,
    snapshot_path: Path,
    root: Path,
) -> Dict[str, Any]:

    root = root.resolve()

    config = load_yaml(
        resolve(
            root,
            str(config_path),
        )
    )

    snapshot_full_path = resolve(
        root,
        str(snapshot_path),
    )

    if not snapshot_full_path.exists():
        return {
            "status":
                "STALE",

            "reason":
                "Committed release evidence "
                "snapshot is missing.",

            "fresh":
                check_release_evidence(
                    config,
                    root=root,
                ),

            "committed":
                None,
        }

    committed = load_json(
        snapshot_full_path
    )

    fresh = check_release_evidence(
        config,
        root=root,
    )

    if committed == fresh:
        return {
            "status":
                "MATCH",

            "reason":
                None,

            "fresh":
                fresh,

            "committed":
                committed,
        }

    return {
        "status":
            "STALE",

        "reason":
            "Committed release evidence does "
            "not match a fresh checker run.",

        "fresh":
            fresh,

        "committed":
            committed,
    }


def main() -> int:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=(
            "configs/operations/"
            "final_release.yaml"
        ),
    )

    parser.add_argument(
        "--snapshot",
        default=(
            "artifacts/operations/"
            "final_release_evidence.json"
        ),
    )

    args = parser.parse_args()

    root = Path(".").resolve()

    result = compare_release_snapshot(
        config_path=Path(
            args.config
        ),
        snapshot_path=Path(
            args.snapshot
        ),
        root=root,
    )

    print(
        "=== FINAL RELEASE SNAPSHOT ==="
    )

    print(
        "Status:",
        result["status"],
    )

    if result["reason"]:
        print(
            "Reason:",
            result["reason"],
        )

    fresh_status = (
        result["fresh"].get(
            "overall_status"
        )
        if result["fresh"]
        else None
    )

    committed_status = (
        result["committed"].get(
            "overall_status"
        )
        if result["committed"]
        else None
    )

    print(
        "Fresh release status:",
        fresh_status,
    )

    print(
        "Committed release status:",
        committed_status,
    )

    if result["status"] == "STALE":
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
