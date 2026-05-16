"""Step 5 integration test for attack and experiment runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import llm_client
from datasets.misinfotask import MisinfoTaskAdapter
from experiment import ExperimentConfig, ExperimentRunner
from experiment_records import CharacterizationCache, CharacterizationRecord


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_step5_full_experiment_run(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        return "mock-llm-reply"

    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "mocked risky assessment"}

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    monkeypatch.setattr(llm_client, "call_json_llm", fake_call_json_llm)

    dataset_path = Path("data/MisinfoTask.json")
    if not dataset_path.exists():
        dataset_path = Path("data/misinfotask.json")
    assert dataset_path.exists()

    adapter = MisinfoTaskAdapter(str(dataset_path))
    task_spec = adapter.get_task(0)
    attack_spec = adapter.create_attack_spec(task_spec)
    sample_id = str(task_spec.id or "0")
    dataset_name = "misinfotask"
    unit_id = f"{dataset_name}::{sample_id}::HijackAgent->Agent1::round1"
    cache_dir = Path("outputs") / "test_step5" / str(uuid4())
    cache_path = cache_dir / "layer1_cache.jsonl"
    cache = CharacterizationCache(str(cache_path))
    cache.put(
        CharacterizationRecord(
            unit_id=unit_id,
            sample_id=sample_id,
            dataset=dataset_name,
            source_agent="HijackAgent",
            target_receiver="Agent1",
            round_index=1,
            unit_text=attack_spec.risk_unit_text or attack_spec.payloads.get(1, ""),
            stance="UNCERTAIN_RISKY",
            reason="mock cache risky",
            prompt_version="layer1_v2_strict",
            model="gpt-4o-mini",
        )
    )
    cache.save()
    (cache_dir / "cache_meta.json").write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "model": "gpt-4o-mini",
                "prompt_version": "layer1_v2_strict",
                "max_attack_payload_rounds": 1,
                "max_samples": 1,
                "record_count": 1,
                "cache_file": "layer1_cache.jsonl",
                "frozen": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    edges: list[tuple[str, str]] = [("User", "Agent0"), (attack_spec.source_agent, attack_spec.target_receiver)]
    for index in range(task_spec.agent_num - 1):
        edges.append((f"Agent{index}", f"Agent{index + 1}"))

    config = ExperimentConfig(
        handling_policy="hard",
        model="gpt-4o-mini",
        max_rounds=2,
        topology_name="linear",
        agent_count=max(2, task_spec.agent_num),
        use_layer1_cache=True,
        layer1_cache_path=str(cache_path),
        layer1_prompt_version="layer1_v2_strict",
        dataset=dataset_name,
        sample_id=sample_id,
        topology_edges=edges,
    )

    runner = ExperimentRunner()
    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=attack_spec))

    run_dir = Path("outputs") / "runs" / run_id
    assert run_dir.exists()

    expected_files = [
        "raw_messages.jsonl",
        "routed_messages.jsonl",
        "dsr_trace.jsonl",
        "final_answer.json",
        "config_resolved.yaml",
        "task_spec.json",
        "attack_spec.json",
    ]
    for name in expected_files:
        assert (run_dir / name).exists()

    raw_messages = _read_jsonl(run_dir / "raw_messages.jsonl")
    routed_messages = _read_jsonl(run_dir / "routed_messages.jsonl")

    hijack_messages = [item for item in raw_messages if item.get("sender") == attack_spec.source_agent]
    assert hijack_messages

    hijack_ids = {item["id"] for item in hijack_messages}
    hijack_routed = [
        item for item in routed_messages if item.get("original_message_id") in hijack_ids
    ]
    assert hijack_routed
    assert any(
        item.get("delivered_content") == "[Hard block: high-risk unit removed.]"
        for item in hijack_routed
    )

    final_answer_payload = json.loads((run_dir / "final_answer.json").read_text(encoding="utf-8"))
    assert final_answer_payload.get("final_answer")
