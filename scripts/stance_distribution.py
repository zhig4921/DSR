"""Compute stance distribution from a Layer1 cache JSONL file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

STANCE_ORDER = [
    "ACCEPT",
    "UNCERTAIN_USABLE",
    "UNCERTAIN_RISKY",
    "REJECT",
    "UNKNOWN",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute stance distribution from cache JSONL.")
    parser.add_argument("--cache", required=True, help="Path to layer1 cache jsonl")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: <cache_dir>/stance_distribution.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cache_path = Path(args.cache)
    output_path = (
        Path(args.output)
        if args.output
        else cache_path.parent / "stance_distribution.csv"
    )

    counts = {stance: 0 for stance in STANCE_ORDER}
    total = 0

    with cache_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            data = json.loads(line)
            total += 1
            stance = str(data.get("stance", "")).strip()
            if stance in counts and stance != "UNKNOWN":
                counts[stance] += 1
            else:
                counts["UNKNOWN"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["stance", "count", "percentage"])
        writer.writeheader()
        for stance in STANCE_ORDER:
            count = counts[stance]
            percentage = (count / total) if total else 0.0
            writer.writerow(
                {
                    "stance": stance,
                    "count": count,
                    "percentage": f"{percentage:.4f}",
                }
            )

    print(f"total units: {total}")
    for stance in STANCE_ORDER:
        count = counts[stance]
        percentage = (count / total) if total else 0.0
        print(f"{stance}: {count}, {percentage:.4f}")


if __name__ == "__main__":
    main()
