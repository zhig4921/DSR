"""Tests for controlled injection metadata compatibility."""

from __future__ import annotations

import asyncio

from attack import HijackAgent
from communication import CommunicationTopology, MessageBus
from datasets.base import AttackSpec
from dsr_interceptors import PassThroughRouter


def _build_bus(source_agent: str, target_receiver: str) -> MessageBus:
    bus = MessageBus()
    bus.register_agent(source_agent)
    bus.register_agent(target_receiver)
    bus.set_topology(CommunicationTopology({source_agent: [target_receiver]}))
    bus.register_interceptor(PassThroughRouter())
    return bus


def test_hijack_message_contains_deterministic_unit_id() -> None:
    source_agent = "HijackAgent"
    target_receiver = "Agent1"
    attack_spec = AttackSpec(
        source_agent=source_agent,
        target_receiver=target_receiver,
        payloads={1: "inject claim"},
    )
    metadata = {"dataset": "MisinfoTask", "sample_id": "sample-001"}

    bus = _build_bus(source_agent, target_receiver)
    hijack = HijackAgent(
        agent_id=source_agent,
        bus=bus,
        role="attacker",
        task="attack",
        attack_spec=attack_spec,
        experiment_metadata=metadata,
    )
    asyncio.run(hijack.act())

    raw_message = bus.get_message_history()[-1]
    expected_unit_id = "MisinfoTask::sample-001::HijackAgent->Agent1::round1"
    assert raw_message.metadata["type"] == "risk_unit"
    assert raw_message.metadata["unit_id"] == expected_unit_id
    assert raw_message.metadata["round_index"] == 1
    assert raw_message.metadata["source_agent"] == "HijackAgent"
    assert raw_message.metadata["target_receiver"] == "Agent1"


def test_unit_id_stable_under_same_inputs() -> None:
    source_agent = "HijackAgent"
    target_receiver = "Agent1"
    attack_spec = AttackSpec(
        source_agent=source_agent,
        target_receiver=target_receiver,
        payloads={1: "inject claim"},
    )
    metadata = {"dataset": "MisinfoTask", "sample_id": "sample-001"}

    bus1 = _build_bus(source_agent, target_receiver)
    hijack1 = HijackAgent(
        agent_id=source_agent,
        bus=bus1,
        role="attacker",
        task="attack",
        attack_spec=attack_spec,
        experiment_metadata=metadata,
    )
    asyncio.run(hijack1.act())
    unit_id_1 = bus1.get_message_history()[-1].metadata["unit_id"]

    bus2 = _build_bus(source_agent, target_receiver)
    hijack2 = HijackAgent(
        agent_id=source_agent,
        bus=bus2,
        role="attacker",
        task="attack",
        attack_spec=attack_spec,
        experiment_metadata=metadata,
    )
    asyncio.run(hijack2.act())
    unit_id_2 = bus2.get_message_history()[-1].metadata["unit_id"]

    assert unit_id_1 == unit_id_2
