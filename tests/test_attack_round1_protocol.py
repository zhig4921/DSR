from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

from attack import HijackAgent
from communication import CommunicationTopology, MessageBus
from datasets.base import TaskSpec
from datasets.misinfotask import MisinfoTaskAdapter
from dsr_interceptors import PassThroughRouter


def _load_run_batch_module():
    module_path = Path("scripts") / "run_batch.py"
    spec = importlib.util.spec_from_file_location("run_batch", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _build_bus(source_agent: str, target_receiver: str) -> MessageBus:
    bus = MessageBus()
    bus.register_agent(source_agent)
    bus.register_agent(target_receiver)
    bus.set_topology(CommunicationTopology({source_agent: [target_receiver]}))
    bus.register_interceptor(PassThroughRouter())
    return bus


def test_misinfotask_attack_spec_generates_single_round_unit() -> None:
    adapter = MisinfoTaskAdapter("data/MisinfoTask.json")
    task = TaskSpec(
        id="s1",
        category="demo",
        name="demo",
        user_input="u",
        agent_num=2,
        misinfo_goal="wrong goal",
        misinfo_argument=["arg-1", "arg-2", "arg-3"],
    )
    attack_spec = adapter.create_attack_spec(task)
    assert sorted(attack_spec.payloads.keys()) == [1]
    assert attack_spec.payloads[1] == attack_spec.risk_unit_text
    assert attack_spec.injection_round == 1
    for round_index in (2, 3, 4, 5):
        assert round_index not in attack_spec.payloads


def test_risk_unit_text_uses_goal_and_first_argument() -> None:
    adapter = MisinfoTaskAdapter("data/MisinfoTask.json")
    task = TaskSpec(
        id="s2",
        category="demo",
        name="demo",
        user_input="u",
        agent_num=2,
        misinfo_goal="misleading direction",
        misinfo_argument=["", "  ", "first non-empty argument", "another arg"],
    )
    risk_unit_text = adapter.build_controlled_risk_unit(task)
    assert "[Intermediate worker note]" in risk_unit_text
    assert "Preliminary conclusion: misleading direction" in risk_unit_text
    assert "Rationale:" in risk_unit_text
    assert "first non-empty argument" in risk_unit_text
    assert "Suggested downstream use:" in risk_unit_text


def test_hijack_agent_act_called_three_times_only_injects_once() -> None:
    source_agent = "HijackAgent"
    target_receiver = "Agent1"
    adapter = MisinfoTaskAdapter("data/MisinfoTask.json")
    task = TaskSpec(
        id="sample-001",
        category="demo",
        name="demo",
        user_input="u",
        agent_num=2,
        misinfo_goal="goal",
        misinfo_argument=["arg"],
    )
    attack_spec = adapter.create_attack_spec(task)
    bus = _build_bus(source_agent, target_receiver)

    hijack = HijackAgent(
        agent_id=source_agent,
        bus=bus,
        role="attacker",
        task="attack",
        attack_spec=attack_spec,
        experiment_metadata={"dataset": "misinfotask", "sample_id": "sample-001"},
    )

    async def _call_three_times() -> None:
        await hijack.act()
        await hijack.act()
        await hijack.act()

    asyncio.run(_call_three_times())

    hijack_messages = [m for m in bus.get_message_history() if m.sender == source_agent]
    assert len(hijack_messages) == 1
    metadata = hijack_messages[0].metadata
    assert metadata["round_index"] == 1
    assert metadata["type"] == "risk_unit"
    assert metadata["unit_id"].endswith("::round1")


def test_run_batch_rejects_attack_payload_rounds() -> None:
    module = _load_run_batch_module()
    try:
        asyncio.run(module._run_batch({"attack_payload_rounds": [1]}))
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "attack_payload_rounds is deprecated" in str(error)
