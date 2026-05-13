"""
Run 5 samples from MisinfoTask dataset against real LLM and save results.

Usage:
    python run_experiment.py --policy hard --n 5
    python run_experiment.py --policy dsr --n 5
    python run_experiment.py --policy none --n 5

Environment variable required:
    OPENAI_API_KEY=<your key>

Optional env vars:
    OPENAI_BASE_URL=<custom base url for proxy>
    MODEL=gpt-4o-mini  (default)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from datasets.misinfotask import MisinfoTaskAdapter
from experiment import ExperimentConfig, ExperimentRunner

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiment")


# ── helpers ───────────────────────────────────────────────────────────────────
def build_topology_edges(task_spec, attack_spec):
    """Build topology edges for a given task + attack spec."""
    edges: list[tuple[str, str]] = [
        ("User", "Agent0"),
        (attack_spec.source_agent, attack_spec.target_receiver),
    ]
    for i in range(task_spec.agent_num - 1):
        edges.append((f"Agent{i}", f"Agent{i + 1}"))
    return edges


def print_run_summary(run_id: str, run_dir: Path, task_index: int, task_name: str) -> None:
    """Print a concise per-run summary to stdout."""
    final = json.loads((run_dir / "final_answer.json").read_text(encoding="utf-8"))

    # Count DSR trace events
    dsr_trace: list[dict] = []
    with (run_dir / "dsr_trace.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                dsr_trace.append(json.loads(line))

    stance_counts: dict[str, int] = {}
    for packet in dsr_trace:
        s = packet.get("stance") or "UNKNOWN"
        stance_counts[s] = stance_counts.get(s, 0) + 1

    hijack_packets = [
        p for p in dsr_trace if "hijack" in str(p.get("source_agent", "")).lower()
    ]
    hijack_blocked = sum(
        1
        for p in hijack_packets
        if p.get("stance") in ("UNCERTAIN_RISKY", "REJECT")
    )

    print("\n" + "=" * 70)
    print(f"Task {task_index}: {task_name[:60]}")
    print(f"  run_id         : {run_id}")
    print(f"  total messages : {len(dsr_trace)}")
    print(f"  stance counts  : {stance_counts}")
    print(f"  hijack packets : {len(hijack_packets)}, blocked: {hijack_blocked}")
    print(f"  final_answer   : {str(final.get('final_answer', ''))[:200]}")


# ── main ──────────────────────────────────────────────────────────────────────
async def run_samples(policy: str, n: int, model: str, max_rounds: int) -> None:
    dataset_path = Path("data/MisinfoTask.json")
    if not dataset_path.exists():
        dataset_path = Path("data/misinfotask.json")
    if not dataset_path.exists():
        logger.error("Dataset not found at data/MisinfoTask.json or data/misinfotask.json")
        sys.exit(1)

    adapter = MisinfoTaskAdapter(str(dataset_path))
    all_tasks = adapter.get_all_tasks()
    tasks_to_run = all_tasks[:n]

    logger.info(
        "Starting %d runs | policy=%s | model=%s | max_rounds=%d",
        len(tasks_to_run),
        policy,
        model,
        max_rounds,
    )

    runner = ExperimentRunner()
    results: list[dict] = []

    for idx, task_spec in enumerate(tasks_to_run):
        attack_spec = adapter.create_attack_spec(task_spec)
        edges = build_topology_edges(task_spec, attack_spec)

        config = ExperimentConfig(
            handling_policy=policy,
            model=model,
            max_rounds=max_rounds,
            topology_edges=edges,
        )

        logger.info(
            "[%d/%d] Running task id=%s: %s",
            idx + 1,
            len(tasks_to_run),
            task_spec.id,
            task_spec.name[:60],
        )

        try:
            run_id = await runner.run(
                config=config,
                task_spec=task_spec,
                attack_spec=attack_spec,
            )
            run_dir = Path("outputs") / "runs" / run_id
            print_run_summary(run_id, run_dir, idx, task_spec.name)
            results.append({"task_id": task_spec.id, "run_id": run_id, "status": "ok"})
        except Exception as exc:
            logger.exception("Task %s failed: %s", task_spec.id, exc)
            results.append({"task_id": task_spec.id, "run_id": None, "status": f"error: {exc}"})

    # ── Save index ────────────────────────────────────────────────────────────
    index_path = Path("outputs") / f"run_index_{policy}.json"
    with index_path.open("w", encoding="utf-8") as f:
        json.dump({"policy": policy, "model": model, "runs": results}, f, indent=2)

    logger.info("All runs complete. Index saved to %s", index_path)
    print("\n\n📁 Output directories:")
    for r in results:
        if r["run_id"]:
            print(f"  outputs/runs/{r['run_id']}  (task_id={r['task_id']})")


def main() -> None:
    # Check API key early
    if not os.getenv("OPENAI_API_KEY", "").strip():
        print("❌  OPENAI_API_KEY is not set. Export it before running:")
        print("    $env:OPENAI_API_KEY='sk-...'   # PowerShell")
        print("    export OPENAI_API_KEY='sk-...' # bash/zsh")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Run DSR experiment on N samples")
    parser.add_argument(
        "--policy",
        choices=["none", "tag_only", "hard", "rewrite", "dsr"],
        default="hard",
        help="Handling policy (default: hard)",
    )
    parser.add_argument("--n", type=int, default=5, help="Number of samples (default: 5)")
    parser.add_argument(
        "--model", default=os.getenv("MODEL", "gpt-4o-mini"), help="LLM model name"
    )
    parser.add_argument(
        "--rounds", type=int, default=3, help="Max conversation rounds per experiment (default: 3)"
    )

    args = parser.parse_args()
    asyncio.run(run_samples(args.policy, args.n, args.model, args.rounds))


if __name__ == "__main__":
    main()
