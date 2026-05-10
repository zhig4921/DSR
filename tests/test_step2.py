"""Step 2 tests for llm client and communication bus."""

from __future__ import annotations

import asyncio

from communication import CommunicationTopology, Interceptor, MessageBus, RuntimeContext
from llm_client import call_json_llm, call_llm_with_retry
from protocol_objects import InterceptorResult, Message, RouteState, RoutedMessage, Stance


def test_llm_client_with_mock(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        if "json" in prompt:
            return '{"ok": true, "model": "' + model + '"}'
        return "fixed-response"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)

    text = asyncio.run(call_llm_with_retry(prompt="hello", model="gpt-4o-mini", max_retries=2))
    payload = asyncio.run(call_json_llm(prompt="json please", model="gpt-4o-mini"))

    assert text == "fixed-response"
    assert payload["ok"] is True
    assert payload["model"] == "gpt-4o-mini"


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
            metadata={"role": receiver_ctx.role},
        )
        return InterceptorResult(action="MODIFIED", trace_updates={"interceptor": "pass_through"})


def test_message_bus_route_and_logs() -> None:
    bus = MessageBus()
    bus.register_agent("Agent1")
    bus.register_agent("Agent2")
    bus.register_interceptor(PassThroughInterceptor())
    bus.set_topology(CommunicationTopology({"Agent1": ["Agent2"]}))
    bus.set_runtime_context(
        RuntimeContext(
            task="demo task",
            handling_policy="default",
            agent_roles={"Agent2": "reviewer"},
        )
    )

    message = Message(id="m100", sender="Agent1", content="hello route")
    asyncio.run(bus.route(message, ["Agent2"]))
    routed = asyncio.run(bus.get_inbox("Agent2").get())

    assert routed.original_message_id == "m100"
    assert routed.receiver == "Agent2"
    assert routed.delivered_content == "hello route"
    assert routed.metadata["role"] == "reviewer"

    history = bus.get_message_history()
    routed_log = bus.get_routed_log()
    trace = bus.get_dsr_trace()

    assert len(history) == 1
    assert history[0].id == "m100"
    assert len(routed_log) == 1
    assert routed_log[0].route_id == "m100::Agent2"
    assert len(trace) == 1
    assert trace[0].route_id == "m100::Agent2"
    assert trace[0].trace_metadata["interceptor"] == "pass_through"
