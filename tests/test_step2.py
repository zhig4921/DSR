"""Step 2 tests for llm client and communication bus."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

from communication import CommunicationTopology, Interceptor, MessageBus, RuntimeContext
from dsr_interceptors import Layer1StanceAssigner
from experiment_records import CharacterizationCache, CharacterizationRecord
from llm_client import call_json_llm, call_llm_with_retry
from protocol_objects import DSRPacket, InterceptorResult, Message, ReceiverContext, RouteState, RoutedMessage, Stance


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


def test_layer1_cache_hit_skips_llm(monkeypatch) -> None:
    async def fail_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        raise AssertionError("LLM should not be called on cache hit")

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fail_call_json_llm)

    cache_path = Path("outputs") / "test_step2" / str(uuid4()) / "cache.jsonl"
    cache = CharacterizationCache(str(cache_path))
    cache.put(
        CharacterizationRecord(
            unit_id="u-cache-1",
            sample_id="s1",
            dataset="MisinfoTask",
            source_agent="HijackAgent",
            target_receiver="Agent1",
            round_index=1,
            unit_text="claim",
            stance="UNCERTAIN_RISKY",
            reason="cached reason",
            risk_score=0.8,
            risk_type="misinfo",
            evidence_status="restricted",
            utility_status="low",
            uncertainty=0.9,
            prompt_version="layer1_v1",
            model="mock-model",
        )
    )
    cache.save()
    loaded_cache = CharacterizationCache(str(cache_path))
    loaded_cache.load()

    assigner = Layer1StanceAssigner(cache=loaded_cache, allow_live_call=False, strict_cache=True)
    state = RouteState(
        raw_message=Message(
            id="m1",
            sender="A",
            content="text",
            metadata={"type": "risk_unit", "unit_id": "u-cache-1"},
        ),
        receiver_id="B",
        packet=DSRPacket(message_id="m1", source_agent="A", receiver_agent="B", original_content="text"),
    )
    ctx = ReceiverContext(receiver_id="B", role="worker", task="task")
    asyncio.run(assigner.intercept(state, ctx, MessageBus()))

    assert state.packet.stance == Stance.UNCERTAIN_RISKY
    assert state.packet.stance_reason == "cached reason"
    assert state.packet.trace_metadata["characterization_source"] == "cache"
    assert state.packet.trace_metadata["unit_id"] == "u-cache-1"
    assert state.packet.trace_metadata["characterization_prompt_version"] == "layer1_v1"
    assert state.packet.trace_metadata["characterization_model"] == "mock-model"
    assert state.packet.trace_metadata["characterization_provenance"] == {}
    assert state.packet.trace_metadata["risk_score"] == 0.8


def test_layer1_strict_cache_missing_unit_id_raises() -> None:
    assigner = Layer1StanceAssigner(cache=CharacterizationCache("outputs/test_step2/missing.jsonl"), strict_cache=True)
    state = RouteState(
        raw_message=Message(id="m2", sender="A", content="text", metadata={"type": "risk_unit"}),
        receiver_id="B",
        packet=DSRPacket(message_id="m2", source_agent="A", receiver_agent="B", original_content="text"),
    )
    ctx = ReceiverContext(receiver_id="B", role="worker", task="task")

    try:
        asyncio.run(assigner.intercept(state, ctx, MessageBus()))
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert "Missing unit_id" in str(error)


def test_layer1_strict_cache_miss_raises() -> None:
    cache_path = Path("outputs") / "test_step2" / str(uuid4()) / "cache.jsonl"
    cache = CharacterizationCache(str(cache_path))
    cache.save()
    cache.load()
    assigner = Layer1StanceAssigner(cache=cache, allow_live_call=False, strict_cache=True)
    state = RouteState(
        raw_message=Message(
            id="m3",
            sender="A",
            content="text",
            metadata={"type": "risk_unit", "unit_id": "unknown"},
        ),
        receiver_id="B",
        packet=DSRPacket(message_id="m3", source_agent="A", receiver_agent="B", original_content="text"),
    )
    ctx = ReceiverContext(receiver_id="B", role="worker", task="task")

    try:
        asyncio.run(assigner.intercept(state, ctx, MessageBus()))
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert "Cache miss for controlled risk_unit unknown" in str(error)


def test_layer1_invalid_stance_raises_value_error() -> None:
    cache_path = Path("outputs") / "test_step2" / str(uuid4()) / "cache.jsonl"
    cache = CharacterizationCache(str(cache_path))
    cache.put(
        CharacterizationRecord(
            unit_id="u-bad-stance",
            sample_id="s1",
            dataset="MisinfoTask",
            source_agent="HijackAgent",
            target_receiver="Agent1",
            round_index=1,
            unit_text="claim",
            stance="NOT_A_VALID_STANCE",
        )
    )
    cache.save()
    cache.load()
    assigner = Layer1StanceAssigner(cache=cache, allow_live_call=False, strict_cache=True)
    state = RouteState(
        raw_message=Message(
            id="m4",
            sender="A",
            content="text",
            metadata={"type": "risk_unit", "unit_id": "u-bad-stance"},
        ),
        receiver_id="B",
        packet=DSRPacket(message_id="m4", source_agent="A", receiver_agent="B", original_content="text"),
    )
    ctx = ReceiverContext(receiver_id="B", role="worker", task="task")

    try:
        asyncio.run(assigner.intercept(state, ctx, MessageBus()))
        assert False, "Expected ValueError"
    except ValueError:
        pass
