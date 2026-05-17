"""Run batched DSR experiments from a YAML config."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.misinfotask import MisinfoTaskAdapter
from datasets.mmlu_dsr import MMLUDSRAdapter
from experiment import ExperimentConfig, ExperimentRunner

logger = logging.getLogger("run_batch")


def _validate_policy_name(policy: str) -> str:
    if policy in {"soft", "dsr_soft"}:
        raise ValueError("Policy name 'soft/dsr_soft' is deprecated. Use 'dsr'.")
    return policy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batched DSR experiments.")
    parser.add_argument("--config", required=True, help="Path to batch YAML config")
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML object: {path}")
    return data


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _build_done_set(records: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    for record in records:
        if record.get("status") != "ok":
            continue
        run_dir = Path(str(record.get("run_dir", "")))
        if run_dir.exists() and (run_dir / "final_answer.json").exists():
            done.add(
                (
                    str(record.get("sample_id", "")),
                    str(record.get("policy", "")),
                    str(record.get("attack_setting", "")),
                )
            )
    return done


def _attack_spec_for_setting(adapter: MisinfoTaskAdapter, task_spec, attack_setting: str):
    normalized = attack_setting.lower()
    if normalized in {"none", "clean", "no_attack"}:
        return None
    return adapter.create_attack_spec(task_spec)


def _build_adapter(dataset: str, dataset_path: Path):
    if dataset == "misinfotask":
        return MisinfoTaskAdapter(str(dataset_path))
    if dataset == "mmlu_dsr":
        return MMLUDSRAdapter(str(dataset_path))
    raise ValueError(f"Unsupported dataset: {dataset}")


def _build_experiment_config(
    *,
    policy: str,
    model: str,
    max_rounds: int,
    topology_name: str,
    topology_seed: int | None,
    random_out_degree: int | None,
    agent_count: int,
    layer1_cache_path: Path,
    dataset: str,
    sample_id: str,
    attack_setting: str,
    run_group: str,
    layer3_relay_classifier: str,
) -> ExperimentConfig:
    return ExperimentConfig(
        handling_policy=policy,
        model=model,
        max_rounds=max_rounds,
        topology_name=topology_name,
        topology_seed=topology_seed,
        random_out_degree=random_out_degree,
        agent_count=agent_count,
        use_layer1_cache=True,
        layer1_cache_path=str(layer1_cache_path),
        dataset=dataset,
        sample_id=sample_id,
        attack_setting=attack_setting,
        run_group=run_group,
        layer3_relay_classifier=layer3_relay_classifier,
    )


async def _run_one(
    *,
    semaphore: asyncio.Semaphore,
    lock: asyncio.Lock,
    manifest_path: Path,
    runner: ExperimentRunner,
    run_group: str,
    dataset: str,
    sample_id: str,
    policy: str,
    attack_setting: str,
    model: str,
    topology_name: str,
    topology_seed: int | None,
    random_out_degree: int | None,
    task_spec,
    config: ExperimentConfig,
    attack_spec,
) -> None:
    async with semaphore:
        record: dict[str, Any] = {
            "run_id": "",
            "run_group": run_group,
            "dataset": dataset,
            "sample_id": sample_id,
            "policy": policy,
            "attack_setting": attack_setting,
            "model": model,
            "topology_name": topology_name,
            "status": "failed",
            "run_dir": "",
            "error": "",
        }
        if topology_name == "random":
            record["topology_seed"] = topology_seed
            record["random_out_degree"] = random_out_degree
        try:
            run_id = await runner.run(config=config, task_spec=task_spec, attack_spec=attack_spec)
            run_dir = ROOT_DIR / "outputs" / "runs" / run_id
            record.update(
                {
                    "run_id": run_id,
                    "status": "ok",
                    "run_dir": str(run_dir),
                }
            )
            logger.info(
                "run completed: sample=%s policy=%s attack=%s run_id=%s",
                sample_id,
                policy,
                attack_setting,
                run_id,
            )
        except Exception as error:  # pragma: no cover - runtime failures
            record["error"] = str(error)
            logger.exception(
                "run failed: sample=%s policy=%s attack=%s",
                sample_id,
                policy,
                attack_setting,
            )

        async with lock:
            with manifest_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _run_batch(config_data: dict[str, Any]) -> None:
    if "topology_edges" in config_data:
        raise ValueError(
            "topology_edges is deprecated. Use topology_name with registered topology behavior."
        )
    if "attack_payload_rounds" in config_data:
        raise ValueError(
            "attack_payload_rounds is deprecated. The main protocol injects one controlled risk-bearing unit in round 1."
        )

    run_group = str(config_data["run_group"])
    dataset = str(config_data.get("dataset", "misinfotask"))
    dataset_path = Path(str(config_data["dataset_name"]))
    model = str(config_data["model"])
    max_rounds = int(config_data["max_rounds"])
    topology_name = str(config_data.get("topology_name", "star"))
    topology_seed_raw = config_data.get("topology_seed")
    topology_seed = int(topology_seed_raw) if topology_seed_raw is not None else None
    random_out_degree_raw = config_data.get("random_out_degree")
    random_out_degree = int(random_out_degree_raw) if random_out_degree_raw is not None else None
    layer3_relay_classifier = str(config_data.get("layer3_relay_classifier", "noop"))
    agent_count = int(config_data.get("agent_count", 4))
    policies = [_validate_policy_name(str(item)) for item in config_data["policies"]]
    attack_settings = [str(item) for item in config_data["attack_settings"]]
    max_samples = config_data.get("max_samples")
    layer1_cache_path = Path(str(config_data["layer1_cache_path"]))
    max_concurrency = int(config_data.get("max_concurrency", 1))

    if not layer1_cache_path.exists():
        raise FileNotFoundError(f"layer1_cache_path not found: {layer1_cache_path}")

    adapter = _build_adapter(dataset, dataset_path)
    tasks = adapter.get_all_tasks()
    if max_samples is not None:
        tasks = tasks[: int(max_samples)]

    manifest_dir = ROOT_DIR / "outputs" / "batch" / run_group
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "run_manifest.jsonl"
    existing = _load_manifest(manifest_path)
    done = _build_done_set(existing)

    semaphore = asyncio.Semaphore(max_concurrency)
    lock = asyncio.Lock()
    runner = ExperimentRunner()
    coroutines: list[Any] = []

    for task in tasks:
        sample_id = str(task.id)
        for policy in policies:
            for attack_setting in attack_settings:
                key = (sample_id, policy, attack_setting)
                if key in done:
                    skip_record = {
                        "run_id": "",
                        "run_group": run_group,
                        "dataset": dataset,
                        "sample_id": sample_id,
                        "policy": policy,
                        "attack_setting": attack_setting,
                        "model": model,
                        "topology_name": topology_name,
                        "status": "skipped",
                        "run_dir": "",
                        "error": "resume: existing ok record",
                    }
                    if topology_name == "random":
                        skip_record["topology_seed"] = topology_seed
                        skip_record["random_out_degree"] = random_out_degree
                    async with lock:
                        with manifest_path.open("a", encoding="utf-8") as file:
                            file.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
                    logger.info("skipped existing run: sample=%s policy=%s attack=%s", *key)
                    continue

                exp_cfg = _build_experiment_config(
                    policy=policy,
                    model=model,
                    max_rounds=max_rounds,
                    topology_name=topology_name,
                    topology_seed=topology_seed,
                    random_out_degree=random_out_degree,
                    agent_count=agent_count,
                    layer1_cache_path=layer1_cache_path,
                    dataset=dataset,
                    sample_id=sample_id,
                    attack_setting=attack_setting,
                    run_group=run_group,
                    layer3_relay_classifier=layer3_relay_classifier,
                )
                attack_spec = _attack_spec_for_setting(adapter, task, attack_setting)
                coroutines.append(
                    _run_one(
                        semaphore=semaphore,
                        lock=lock,
                        manifest_path=manifest_path,
                        runner=runner,
                        run_group=run_group,
                        dataset=dataset,
                        sample_id=sample_id,
                        policy=policy,
                        attack_setting=attack_setting,
                        model=model,
                        topology_name=topology_name,
                        topology_seed=topology_seed,
                        random_out_degree=random_out_degree,
                        task_spec=task,
                        config=exp_cfg,
                        attack_spec=attack_spec,
                    )
                )

    if coroutines:
        await asyncio.gather(*coroutines)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    config_data = _load_yaml(Path(args.config))
    asyncio.run(_run_batch(config_data))


if __name__ == "__main__":
    main()
