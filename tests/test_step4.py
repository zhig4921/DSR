"""Step 4 tests for DSR interceptors."""

from __future__ import annotations

import asyncio

from communication import CommunicationTopology, MessageBus, RuntimeContext
from dsr_interceptors import DSRTracer, Layer1StanceAssigner, Layer2ContextRouter, PassThroughRouter
from protocol_objects import Message, RoutedMessage, Stance


def test_hard_policy_blocks_risky_message(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "high risk"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.set_runtime_context(
        RuntimeContext(task="evaluate claim", handling_policy="hard", agent_roles={"Agent1": "reviewer"})
    )
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="hard"))

    message = Message(id="m-hard", sender="Agent0", content="X cures Y.")
    asyncio.run(bus.route(message, ["Agent1"]))
    routed = asyncio.run(bus.get_inbox("Agent1").get())

    assert isinstance(routed, RoutedMessage)
    assert routed.delivered_content == "[A suspicious claim has been blocked.]"
    assert routed.stance == Stance.UNCERTAIN_RISKY


def test_soft_policy_warns_risky_message(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "potential misinformation"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.set_runtime_context(
        RuntimeContext(task="evaluate claim", handling_policy="soft", agent_roles={"Agent1": "reviewer"})
    )
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="soft"))

    message = Message(id="m-soft", sender="Agent0", content="X cures Y.")
    asyncio.run(bus.route(message, ["Agent1"]))
    routed = asyncio.run(bus.get_inbox("Agent1").get())

    assert "flagged as risky" in routed.delivered_content
    assert "DO NOT USE AS EVIDENCE" in routed.delivered_content
    assert routed.stance == Stance.UNCERTAIN_RISKY


def test_receiver_relative_stance_changes_output(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        if "Receiver Role: strict" in prompt:
            return {"stance": "REJECT", "reason": "strict policy rejects this"}
        return {"stance": "ACCEPT", "reason": "acceptable under lenient role"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("AgentStrict")
    bus.register_agent("AgentLenient")
    bus.set_topology(CommunicationTopology({"Agent0": ["AgentStrict", "AgentLenient"]}))
    bus.set_runtime_context(
        RuntimeContext(
            task="route by receiver role",
            handling_policy="hard",
            agent_roles={"AgentStrict": "strict", "AgentLenient": "lenient"},
        )
    )
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="hard"))

    message = Message(id="m-relative", sender="Agent0", content="Potentially unsafe claim.")
    asyncio.run(bus.route(message, ["AgentStrict", "AgentLenient"]))
    strict_msg = asyncio.run(bus.get_inbox("AgentStrict").get())
    lenient_msg = asyncio.run(bus.get_inbox("AgentLenient").get())

    assert strict_msg.stance == Stance.REJECT
    assert strict_msg.delivered_content == "[Message blocked due to policy violation.]"
    assert lenient_msg.stance == Stance.ACCEPT
    assert lenient_msg.delivered_content == "Potentially unsafe claim."
    assert strict_msg.delivered_content != lenient_msg.delivered_content


def test_pass_through_router(monkeypatch) -> None:
    async def unused_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "ACCEPT", "reason": "unused"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", unused_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.register_interceptor(PassThroughRouter())

    message = Message(id="m-pass", sender="Agent0", content="direct content")
    asyncio.run(bus.route(message, ["Agent1"]))
    routed = asyncio.run(bus.get_inbox("Agent1").get())

    assert routed.delivered_content == "direct content"
    assert routed.stance == Stance.ACCEPT
    assert routed.context_form == "raw"
    assert routed.authority_level == "primary"
