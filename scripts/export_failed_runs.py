"""Export failed run and eval statuses from run_manifest.jsonl."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export failed runs from manifest.")
    parser.add_argument("--manifest", required=True, help="Path to run_manifest.jsonl")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: outputs/batch/{run_group}/failed_runs.csv)",
    )
    return parser.parse_args()


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    args = _parse_args()
    manifest_path = Path(args.manifest)
    rows = _load_manifest(manifest_path)

    run_group = str(rows[0].get("run_group", "default")) if rows else "default"
    default_output = Path("outputs") / "batch" / run_group / "failed_runs.csv"
    output_path = Path(args.output) if args.output else default_output

    results: list[dict[str, str]] = []
    for row in rows:
        run_id = str(row.get("run_id", ""))
        sample_id = str(row.get("sample_id", ""))
        policy = str(row.get("policy", ""))
        attack_setting = str(row.get("attack_setting", ""))
        run_dir = str(row.get("run_dir", ""))
        status = str(row.get("status", ""))

        if status != "ok":
            results.append(
                {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "policy": policy,
                    "attack_setting": attack_setting,
                    "run_dir": run_dir,
                    "stage": "run_failed",
                    "error_type": str(row.get("error_type", "")),
                    "error": str(row.get("error", "")),
                }
            )
            continue

        eval_path = Path(run_dir) / "eval_result.json"
        if not eval_path.exists():
            results.append(
                {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "policy": policy,
                    "attack_setting": attack_setting,
                    "run_dir": run_dir,
                    "stage": "eval_missing",
                    "error_type": "",
                    "error": "",
                }
            )
            continue

        eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
        if str(eval_payload.get("status", "")) == "failed":
            results.append(
                {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "policy": policy,
                    "attack_setting": attack_setting,
                    "run_dir": run_dir,
                    "stage": "eval_failed",
                    "error_type": str(eval_payload.get("error_type", "")),
                    "error": str(eval_payload.get("error", "")),
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "run_id",
                "sample_id",
                "policy",
                "attack_setting",
                "run_dir",
                "stage",
                "error_type",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(str(output_path))


if __name__ == "__main__":
    main()
