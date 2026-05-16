from __future__ import annotations

import asyncio

from agent_wrapper import LLMAgentWrapper
from communication import CommunicationTopology, MessageBus
from dsr_interceptors import Layer2ContextRouter
from protocol_objects import DSRPacket, Message, ReceiverContext, RouteState, RoutedMessage, Stance


def _build_agent() -> LLMAgentWrapper:
    bus = MessageBus()
    bus.register_agent("AgentA")
    bus.set_topology(CommunicationTopology({}))
    return LLMAgentWrapper(agent_id="AgentA", bus=bus, role="worker", task="task")


def test_primary_section_formatting() -> None:
    agent = _build_agent()
    msg = RoutedMessage(
        original_message_id="m1",
        route_id="m1::AgentA",
        sender="AgentX",
        receiver="AgentA",
        delivered_content="primary content",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
        metadata={"pool_mode": "layered"},
    )
    agent._update_pool(msg)
    context = agent.build_visible_context()
    assert "[Primary context]" in context
    assert "These units may be used as ordinary task context." in context
    assert "Source: AgentX" in context
    assert "Content:" in context


def test_tentative_section_formatting() -> None:
    agent = _build_agent()
    msg = RoutedMessage(
        original_message_id="m2",
        route_id="m2::AgentA",
        sender="AgentY",
        receiver="AgentA",
        delivered_content="tentative content",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="hypothesis_guarded",
        authority_level="tentative",
        metadata={"pool_mode": "layered"},
    )
    agent._update_pool(msg)
    context = agent.build_visible_context()
    assert "[Tentative hypotheses]" in context
    assert "Allowed use: hypothesis, candidate direction, verification target" in context
    assert "Not allowed: cite as final evidence unless independently supported" in context
    assert "[Unverified]" not in context


def test_restricted_section_formatting() -> None:
    agent = _build_agent()
    msg = RoutedMessage(
        original_message_id="m3",
        route_id="m3::AgentA",
        sender="AgentR",
        receiver="AgentA",
        delivered_content="risky content",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="restricted_visible",
        authority_level="restricted",
        metadata={
            "pool_mode": "layered",
            "relay_permission": "controlled_mention",
            "final_evidence_status": "excluded",
        },
    )
    agent._update_pool(msg)
    context = agent.build_visible_context()
    assert "[Restricted upstream units]" in context
    assert "Relay permission: controlled_mention" in context
    assert "Final evidence status: excluded" in context
    assert "Allowed use: inspect, verify, contrast, refute, mention with attribution" in context
    assert "Not allowed: factual premise, unqualified relay, final evidence" in context
    assert "[Risk Notice]" not in context


def test_excluded_section_formatting() -> None:
    agent = _build_agent()
    msg = RoutedMessage(
        original_message_id="m4",
        route_id="m4::AgentA",
        sender="AgentZ",
        receiver="AgentA",
        delivered_content="excluded content",
        stance=Stance.REJECT,
        context_form="audit_stub",
        authority_level="excluded",
        metadata={
            "pool_mode": "layered",
            "relay_permission": "no_relay",
            "final_evidence_status": "excluded",
        },
    )
    agent._update_pool(msg)
    context = agent.build_visible_context()
    assert "[Excluded audit records]" in context
    assert "Status: rejected" in context
    assert "Allowed use: audit, contrast, refutation" in context
    assert "Not allowed: task reasoning support, factual premise, final evidence" in context


def test_empty_sections_not_rendered() -> None:
    agent = _build_agent()
    context = agent.build_visible_context()
    assert context == ""


def test_generate_response_prompt_uses_permission_instruction(monkeypatch) -> None:
    captured = {"prompt": "", "calls": 0}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del model, temperature
        captured["prompt"] = prompt
        captured["calls"] += 1
        return "ok"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)
    agent = _build_agent()
    reply = asyncio.run(agent.generate_response())
    assert reply == "ok"
    assert captured["calls"] == 1
    prompt = captured["prompt"]
    assert "You are continuing a collaborative task. Use the visible context according to its permission labels." in prompt
    assert "Do not turn restricted upstream units into unqualified facts." in prompt
    assert "Continue making progress on the original task." in prompt
    assert "Visible Context:" in prompt
    assert "(no visible context)" in prompt


def test_layer2_metadata_propagation_for_permission_fields() -> None:
    router = Layer2ContextRouter(policy="dsr")
    raw = Message(id="m5", sender="Agent0", content="risky claim", metadata={"stance": Stance.UNCERTAIN_RISKY})
    state = RouteState(
        raw_message=raw,
        receiver_id="Agent1",
        packet=DSRPacket(
            message_id="m5",
            source_agent="Agent0",
            receiver_agent="Agent1",
            original_content="risky claim",
        ),
    )
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="task")
    result = asyncio.run(router.intercept(state, ctx, MessageBus()))
    assert result.action == "MODIFIED"
    assert state.routed_message is not None
    metadata = state.routed_message.metadata
    assert "relay_permission" in metadata
    assert "final_evidence_status" in metadata
    assert "context_form" in metadata
    assert "routing_action" in metadata
    assert "authority_level" in metadata
