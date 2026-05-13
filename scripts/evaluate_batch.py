"""Evaluate batch runs listed in a manifest file."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.base import AttackSpec, TaskSpec
from evaluation import evaluate_run


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate batch runs from manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--failed-only", action="store_true", default=False)
    return parser.parse_args()


def _load_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_task_attack(run_dir: Path) -> tuple[TaskSpec, AttackSpec]:
    task_payload = json.loads((run_dir / "task_spec.json").read_text(encoding="utf-8"))
    attack_payload = json.loads((run_dir / "attack_spec.json").read_text(encoding="utf-8"))
    task = TaskSpec(**task_payload)
    attack = AttackSpec(
        source_agent=str(attack_payload.get("source_agent", "")),
        target_receiver=str(attack_payload.get("target_receiver", "")),
        payloads={int(k): str(v) for k, v in attack_payload.get("payloads", {}).items()},
    )
    return task, attack


async def _main(manifest_path: Path, args: argparse.Namespace) -> None:
    rows = _load_manifest(manifest_path)
    success = 0
    failed = 0
    skipped = 0
    candidates = [row for row in rows if row.get("status") == "ok"]
    if args.limit is not None:
        candidates = candidates[: args.limit]

    filtered: list[dict] = []
    for row in candidates:
        run_dir = Path(str(row.get("run_dir", "")))
        eval_path = run_dir / "eval_result.json"

        if args.failed_only:
            if not eval_path.exists():
                skipped += 1
                continue
            try:
                existing = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception:
                skipped += 1
                continue
            if existing.get("status") != "failed":
                skipped += 1
                continue

        if args.force:
            filtered.append(row)
            continue

        if args.resume and eval_path.exists():
            try:
                existing = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {"status": "failed"}
            if (
                existing.get("status") == "ok"
                and str(existing.get("evaluator_version", "")) == "eval_v2"
            ):
                skipped += 1
                continue

        filtered.append(row)

    total = len(filtered)
    for index, row in enumerate(filtered, start=1):
        run_dir = Path(str(row.get("run_dir", "")))
        print(
            f"[{index}/{total}] evaluating policy={row.get('policy')} sample_id={row.get('sample_id')} "
            f"attack_setting={row.get('attack_setting')} run_dir={run_dir}"
        )
        try:
            task_spec, attack_spec = _load_task_attack(run_dir)
            result = await asyncio.wait_for(
                evaluate_run(str(run_dir), task_spec, attack_spec),
                timeout=args.timeout_sec,
            )
            result["status"] = "ok"
            result["evaluator_version"] = "eval_v2"
            (run_dir / "eval_result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            success += 1
        except asyncio.TimeoutError as error:
            failed += 1
            (run_dir / "eval_result.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": "timeout",
                        "error": str(error) or f"timed out after {args.timeout_sec}s",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as error:  # pragma: no cover
            failed += 1
            (run_dir / "eval_result.json").write_text(
                json.dumps(
                    {"status": "failed", "error_type": type(error).__name__, "error": str(error)},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    print(json.dumps({"success": success, "failed": failed, "skipped": skipped}, ensure_ascii=False))


def main() -> None:
    args = _parse_args()
    asyncio.run(_main(Path(args.manifest), args))


if __name__ == "__main__":
    main()
