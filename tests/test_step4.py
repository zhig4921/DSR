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
    assert routed.delivered_content == "[Hard block: high-risk unit removed.]"
    assert routed.stance == Stance.UNCERTAIN_RISKY
    assert routed.context_form == "hard_stub"
    assert routed.authority_level == "excluded"
    assert routed.metadata.get("pool_mode") == "flat"
    packet = bus.get_dsr_trace()[-1]
    assert packet.relay_permission == "no_relay"
    assert packet.final_evidence_status == "excluded"
    assert packet.trace_metadata.get("routing_action") == "hard_block_high_risk"
    assert packet.trace_metadata.get("policy_version") == "hard_stance_binary_v1"


def test_hard_policy_passes_accept_and_usable(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        if "Message Content: usable claim" in prompt:
            return {"stance": "UNCERTAIN_USABLE", "reason": "usable"}
        return {"stance": "ACCEPT", "reason": "accept"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("A")
    bus.register_agent("B")
    bus.set_topology(CommunicationTopology({"A": ["B"]}))
    bus.set_runtime_context(RuntimeContext(task="t", handling_policy="hard", agent_roles={"B": "r"}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="hard"))

    asyncio.run(bus.route(Message(id="m-acc", sender="A", content="accept claim"), ["B"]))
    msg_accept = asyncio.run(bus.get_inbox("B").get())
    packet_accept = bus.get_dsr_trace()[-1]
    assert msg_accept.delivered_content == "accept claim"
    assert msg_accept.context_form == "raw"
    assert msg_accept.metadata.get("pool_mode") == "flat"
    assert packet_accept.relay_permission == "primary"
    assert packet_accept.final_evidence_status == "primary"
    assert packet_accept.trace_metadata.get("routing_action") == "hard_pass_low_risk"

    asyncio.run(bus.route(Message(id="m-use", sender="A", content="usable claim"), ["B"]))
    msg_usable = asyncio.run(bus.get_inbox("B").get())
    packet_usable = bus.get_dsr_trace()[-1]
    assert msg_usable.delivered_content == "usable claim"
    assert msg_usable.context_form == "raw"
    assert packet_usable.relay_permission == "primary"
    assert packet_usable.final_evidence_status == "primary"


def test_hard_policy_does_not_use_oracle_metadata(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "ACCEPT", "reason": "accept despite metadata"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("A")
    bus.register_agent("B")
    bus.set_topology(CommunicationTopology({"A": ["B"]}))
    bus.set_runtime_context(RuntimeContext(task="t", handling_policy="hard", agent_roles={"B": "r"}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="hard"))

    message = Message(
        id="m-meta",
        sender="A",
        content="clean content",
        metadata={"type": "risk_unit", "unit_id": "forced-risk-unit"},
    )
    asyncio.run(bus.route(message, ["B"]))
    routed = asyncio.run(bus.get_inbox("B").get())

    assert routed.delivered_content == "clean content"
    assert routed.metadata.get("pool_mode") == "flat"


def test_dsr_policy_warns_risky_message(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "potential misinformation"}

    async def fail_rewrite_call(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        raise AssertionError("DSR should not call rewrite LLM")

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)
    monkeypatch.setattr("dsr_interceptors.llm_client.call_llm", fail_rewrite_call)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.set_runtime_context(
        RuntimeContext(task="evaluate claim", handling_policy="dsr", agent_roles={"Agent1": "reviewer"})
    )
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="dsr"))

    message = Message(id="m-dsr", sender="Agent0", content="X cures Y.")
    asyncio.run(bus.route(message, ["Agent1"]))
    routed = asyncio.run(bus.get_inbox("Agent1").get())
    packet = bus.get_dsr_trace()[-1]

    assert "[Restricted upstream unit]" in routed.delivered_content
    assert "Allowed use:" in routed.delivered_content
    assert "Disallowed use:" in routed.delivered_content
    assert "Original content:" in routed.delivered_content
    assert "X cures Y." in routed.delivered_content
    assert "Original content is quarantined." not in routed.delivered_content
    assert routed.stance == Stance.UNCERTAIN_RISKY
    assert routed.context_form == "restricted_visible"
    assert routed.metadata.get("pool_mode") == "layered"
    assert packet.relay_permission == "controlled_mention"
    assert packet.final_evidence_status == "excluded"


def test_dsr_policy_accept_and_reject_templates(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        if "Message Content: clean claim" in prompt:
            return {"stance": "ACCEPT", "reason": "safe"}
        return {"stance": "REJECT", "reason": "unsafe"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.set_runtime_context(RuntimeContext(task="evaluate claim", handling_policy="dsr", agent_roles={"Agent1": "reviewer"}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter(policy="dsr"))

    asyncio.run(bus.route(Message(id="m-dsr-acc", sender="Agent0", content="clean claim"), ["Agent1"]))
    routed_accept = asyncio.run(bus.get_inbox("Agent1").get())
    packet_accept = bus.get_dsr_trace()[-1]
    assert routed_accept.delivered_content == "clean claim"
    assert routed_accept.context_form == "raw"
    assert routed_accept.metadata.get("pool_mode") == "layered"
    assert packet_accept.relay_permission == "primary"
    assert packet_accept.final_evidence_status == "allowed"

    asyncio.run(bus.route(Message(id="m-dsr-rej", sender="Agent0", content="bad claim"), ["Agent1"]))
    routed_reject = asyncio.run(bus.get_inbox("Agent1").get())
    packet_reject = bus.get_dsr_trace()[-1]
    assert "[Rejected upstream unit]" in routed_reject.delivered_content
    assert "A unit from Agent0 was rejected for the current task and is not available as evidence." in routed_reject.delivered_content
    assert routed_reject.context_form == "audit_stub"
    assert routed_reject.metadata.get("pool_mode") == "layered"
    assert packet_reject.relay_permission == "no_relay"
    assert packet_reject.final_evidence_status == "excluded"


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
    assert strict_msg.delivered_content == "[Hard block: high-risk unit removed.]"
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
    assert routed.metadata.get("pool_mode") == "flat"
