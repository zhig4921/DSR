"""Freeze an existing Layer-1 cache into a reusable baseline directory."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import re


ROUND_PATTERN = re.compile(r"::round(\d+)$")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze Layer-1 cache with metadata.")
    parser.add_argument("--input-cache", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-version", required=True)
    parser.add_argument("--max-attack-payload-rounds", type=int, required=True)
    parser.add_argument("--max-samples", type=int, required=True)
    return parser.parse_args()


def _extract_round_index(unit_id: str) -> int | None:
    match = ROUND_PATTERN.search(unit_id)
    if not match:
        return None
    return int(match.group(1))


def main() -> None:
    args = _parse_args()
    input_cache = Path(args.input_cache)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_cache = output_dir / "layer1_cache.jsonl"
    shutil.copy2(input_cache, target_cache)

    record_count = 0
    with target_cache.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            record_count += 1
            unit_id = str(payload.get("unit_id", ""))
            round_index = _extract_round_index(unit_id)
            if round_index is None:
                raise ValueError(f"Missing round suffix in unit_id: {unit_id}")
            if round_index != 1:
                raise ValueError(f"Expected only round1 unit_ids, got round{round_index}: {unit_id}")

    meta = {
        "dataset": args.dataset,
        "model": args.model,
        "prompt_version": args.prompt_version,
        "max_attack_payload_rounds": args.max_attack_payload_rounds,
        "max_samples": args.max_samples,
        "record_count": record_count,
        "cache_file": "layer1_cache.jsonl",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen": True,
    }
    (output_dir / "cache_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(str(output_dir))


if __name__ == "__main__":
    main()
