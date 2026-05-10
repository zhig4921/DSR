"""Step 3 tests for agent wrapper layer."""

from __future__ import annotations

import asyncio

from agent_wrapper import LLMAgentWrapper
from communication import CommunicationTopology, Interceptor, MessageBus
from protocol_objects import InterceptorResult, RouteState, RoutedMessage, Stance


class PassThroughInterceptor(Interceptor):
    async def intercept(self, route_state: RouteState, receiver_ctx, bus: MessageBus) -> InterceptorResult:
        route_state.routed_message = RoutedMessage(
            original_message_id=route_state.raw_message.id,
            route_id=route_state.packet.route_id,
            sender=route_state.raw_message.sender,
            receiver=route_state.receiver_id,
            delivered_content=route_state.raw_message.content,
            stance=Stance.ACCEPT,
            context_form="raw",
            authority_level="primary",
        )
        return InterceptorResult(action="MODIFIED", trace_updates={"mode": "pass"})


def test_base_pool_update_and_context_build() -> None:
    bus = MessageBus()
    bus.register_agent("TestAgent")
    bus.set_topology(CommunicationTopology({"Agent1": ["TestAgent"]}))
    agent = LLMAgentWrapper(agent_id="TestAgent", bus=bus, role="analyst", task="compare prices")

    routed = RoutedMessage(
        original_message_id="m1",
        route_id="m1::TestAgent",
        sender="Agent1",
        receiver="TestAgent",
        delivered_content="A is cheaper than B",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="annotated",
        authority_level="tentative",
    )
    asyncio.run(bus.get_inbox("TestAgent").put(routed))
    received = asyncio.run(agent.receive())

    assert received is not None
    context = agent.build_visible_context()
    assert " [Unverified]: A is cheaper than B" in context


def test_llm_agent_act_with_mock(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        return "mock-reply"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.register_interceptor(PassThroughInterceptor())
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))

    agent0 = LLMAgentWrapper(agent_id="Agent0", bus=bus, role="planner", task="handle query")
    agent1 = LLMAgentWrapper(agent_id="Agent1", bus=bus, role="worker", task="follow up")

    incoming = RoutedMessage(
        original_message_id="u1",
        route_id="u1::Agent0",
        sender="User",
        receiver="Agent0",
        delivered_content="hello",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
    )
    asyncio.run(bus.get_inbox("Agent0").put(incoming))

    asyncio.run(agent0.act())
    received_by_agent1 = asyncio.run(agent1.receive(timeout=0.2))

    assert received_by_agent1 is not None
    assert received_by_agent1.sender == "Agent0"
    assert received_by_agent1.receiver == "Agent1"
    assert received_by_agent1.delivered_content == "mock-reply"


def test_receive_timeout_returns_none() -> None:
    bus = MessageBus()
    bus.register_agent("IdleAgent")
    bus.set_topology(CommunicationTopology({}))
    agent = LLMAgentWrapper(agent_id="IdleAgent", bus=bus, role="idle", task="none")

    result = asyncio.run(agent.receive(timeout=0.1))
    assert result is None
