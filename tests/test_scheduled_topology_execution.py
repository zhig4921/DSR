from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import llm_client

from datasets.base import TaskSpec
from experiment import ExperimentConfig, ExperimentFactory, ExperimentRunner
from topology_registry import TopologyRegistry
from agent_wrapper import LLMAgentWrapper


def _load_run_batch_module():
    module_path = Path("scripts") / "run_batch.py"
    spec = importlib.util.spec_from_file_location("run_batch", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_run_batch_rejects_topology_edges_deprecated() -> None:
    module = _load_run_batch_module()
    try:
        asyncio.run(module._run_batch({"topology_edges": [["User", "Agent0"]]}))
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "topology_edges is deprecated" in str(error)


def test_star_topology_smoke_run_includes_agent2_agent3_and_topology_file(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del prompt, model, temperature
        return "mock-llm-reply"

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)

    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="scheduled-star-1",
        category="demo",
        name="scheduled-star",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="none",
        model="gpt-4o-mini",
        max_rounds=2,
        topology_name="star",
        agent_count=4,
        attack_setting="clean",
    )

    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    run_dir = Path("outputs") / "runs" / run_id
    routed = _read_jsonl(run_dir / "routed_messages.jsonl")

    assert any(item.get("sender") == "Agent0" and item.get("receiver") == "Agent2" for item in routed)
    assert any(item.get("sender") == "Agent0" and item.get("receiver") == "Agent3" for item in routed)
    assert any(
        item.get("sender") in {"Agent2", "Agent3"} or item.get("receiver") in {"Agent2", "Agent3"}
        for item in routed
    )

    topology_path = run_dir / "topology_resolved.json"
    assert topology_path.exists()
    payload = json.loads(topology_path.read_text(encoding="utf-8"))
    assert "name" in payload
    assert "edges" in payload
    assert "setup_routes" in payload
    assert "schedule_mode" in payload


def test_scheduled_sender_multi_receiver_generates_once(monkeypatch) -> None:
    call_counts: dict[str, int] = {"agent0": 0, "other": 0}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del model, temperature
        if "Role: coordinator" in prompt:
            call_counts["agent0"] += 1
        else:
            call_counts["other"] += 1
        return "scheduled-reply"

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)

    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="scheduled-star-2",
        category="demo",
        name="scheduled-star-once",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="none",
        model="gpt-4o-mini",
        max_rounds=0,
        topology_name="star",
        agent_count=4,
        attack_setting="clean",
    )

    asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    assert call_counts["agent0"] == 1


def test_full_topology_round_barrier_no_recursive_same_round_consumption(monkeypatch) -> None:
    consume_flags: list[bool] = []
    original_act_to = LLMAgentWrapper.act_to

    async def spying_act_to(
        self,
        receivers: list[str],
        consume_inbox: bool = True,
        message_metadata: dict | None = None,
    ):
        consume_flags.append(consume_inbox)
        return await original_act_to(
            self,
            receivers,
            consume_inbox=consume_inbox,
            message_metadata=message_metadata,
        )

    monkeypatch.setattr(LLMAgentWrapper, "act_to", spying_act_to)

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del prompt, model, temperature
        return "ok"

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="full-barrier-1",
        category="demo",
        name="full-barrier",
        user_input="task-seed",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="none",
        model="gpt-4o-mini",
        max_rounds=1,
        topology_name="full",
        agent_count=2,
        attack_setting="clean",
    )

    asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    # setup phase may call act_to with default behavior; round scheduled phase must pass consume_inbox=False.
    assert False in consume_flags


def test_setup_and_round_messages_include_round_and_phase_metadata(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del prompt, model, temperature
        return "ok"

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="meta-round-phase-1",
        category="demo",
        name="meta-round-phase",
        user_input="seed task",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="none",
        model="gpt-4o-mini",
        max_rounds=1,
        topology_name="star",
        agent_count=4,
        attack_setting="clean",
    )
    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    run_dir = Path("outputs") / "runs" / run_id
    raw_messages = _read_jsonl(run_dir / "raw_messages.jsonl")

    setup_msg = next(
        item
        for item in raw_messages
        if item.get("sender") == "Agent0"
        and item.get("metadata", {}).get("topology_phase") == "setup"
    )
    assert setup_msg["metadata"]["round_index"] == 0
    assert setup_msg["metadata"]["topology_scheduled"] is True

    round_msg = next(
        item
        for item in raw_messages
        if item.get("sender") in {"Agent1", "Agent2", "Agent3"}
        and item.get("metadata", {}).get("topology_phase") == "round1"
    )
    assert round_msg["metadata"]["round_index"] == 1
    assert round_msg["metadata"]["topology_scheduled"] is True


def test_runtime_unit_id_no_unknown_round_for_scheduled_messages(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del prompt, model, temperature
        return "ok"

    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        return {"stance": "ACCEPT", "reason": "ok", "risk_score": 0.1}

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="meta-runtime-id-1",
        category="demo",
        name="meta-runtime-id",
        user_input="seed task",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="hard",
        model="gpt-4o-mini",
        max_rounds=2,
        topology_name="star",
        agent_count=4,
        attack_setting="clean",
    )
    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    run_dir = Path("outputs") / "runs" / run_id
    dsr_trace = _read_jsonl(run_dir / "dsr_trace.jsonl")
    runtime_ids = [
        item.get("trace_metadata", {}).get("runtime_unit_id", "")
        for item in dsr_trace
        if item.get("trace_metadata", {}).get("characterization_source") in {"live", "runtime_cache", "live_fallback"}
    ]
    assert runtime_ids
    assert all("unknown_round" not in rid for rid in runtime_ids)


def test_random_setup_route_allowed_even_if_not_in_random_edges() -> None:
    spec = TopologyRegistry.build("random", agent_count=4, seed=42, random_out_degree=1)
    out_of_agent0 = {receiver for sender, receiver in spec.edges if sender == "Agent0" and receiver.startswith("Agent")}
    missing_worker = next(agent for agent in ("Agent1", "Agent2", "Agent3") if agent not in out_of_agent0)
    assert ("Agent0", missing_worker) in spec.setup_routes
    assert ("Agent0", missing_worker) not in spec.edges

    config = ExperimentConfig(
        handling_policy="none",
        topology_name="random",
        topology_seed=42,
        random_out_degree=1,
        agent_count=4,
    )
    task_spec = TaskSpec(
        id="random-setup-allow",
        category="demo",
        name="demo",
        user_input="u",
        agent_num=2,
        ground_truth=["ok"],
    )
    bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=task_spec, attack_spec=None, config=config)
    assert bus.get_receivers("Agent0")
    assert missing_worker in bus.get_receivers("Agent0")
