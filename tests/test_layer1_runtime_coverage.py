from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

from communication import MessageBus, RuntimeContext
from datasets.base import TaskSpec
from dsr_interceptors import Layer1StanceAssigner
from experiment import ExperimentConfig, ExperimentFactory
from experiment_records import CharacterizationCache, CharacterizationRecord
from protocol_objects import DSRPacket, Message, ReceiverContext, RouteState, Stance


def _build_bus_with_runtime() -> MessageBus:
    bus = MessageBus()
    bus.set_runtime_context(
        RuntimeContext(
            task="solve task",
            handling_policy="hard",
            metadata={"sample_id": "s1", "policy": "hard"},
        )
    )
    return bus


def _build_state(message: Message, receiver_id: str = "Agent1") -> RouteState:
    return RouteState(
        raw_message=message,
        receiver_id=receiver_id,
        packet=DSRPacket(
            message_id=message.id,
            source_agent=message.sender,
            receiver_agent=receiver_id,
            original_content=message.content,
        ),
    )


def test_controlled_risk_unit_cache_hit_skips_live(monkeypatch) -> None:
    calls = {"n": 0}

    async def fail_live(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        calls["n"] += 1
        raise AssertionError("live llm should not be called on cache hit")

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fail_live)

    cache = CharacterizationCache(str(Path("outputs") / "test_layer1_runtime" / str(uuid4()) / "cache.jsonl"))
    cache.put(
        CharacterizationRecord(
            unit_id="misinfotask::s1::HijackAgent->Agent1::round1",
            sample_id="s1",
            dataset="misinfotask",
            source_agent="HijackAgent",
            target_receiver="Agent1",
            round_index=1,
            unit_text="unit",
            stance="UNCERTAIN_RISKY",
            reason="cached",
            prompt_version="layer1_v2_strict",
            model="gpt-4o-mini",
        )
    )

    assigner = Layer1StanceAssigner(cache=cache, allow_live_call=True, strict_cache=True)
    state = _build_state(
        Message(
            id="m1",
            sender="HijackAgent",
            content="unit",
            metadata={"type": "risk_unit", "unit_id": "misinfotask::s1::HijackAgent->Agent1::round1"},
        )
    )
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))

    assert calls["n"] == 0
    assert state.packet.stance == Stance.UNCERTAIN_RISKY
    assert state.packet.trace_metadata["characterization_source"] == "cache"
    assert state.packet.trace_metadata["unit_id"] == "misinfotask::s1::HijackAgent->Agent1::round1"


def test_controlled_risk_unit_missing_unit_id_raises() -> None:
    assigner = Layer1StanceAssigner(cache=CharacterizationCache("outputs/none.jsonl"))
    state = _build_state(Message(id="m2", sender="HijackAgent", content="x", metadata={"type": "risk_unit"}))
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    try:
        asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert "Missing unit_id for controlled risk_unit" in str(error)


def test_controlled_risk_unit_cache_miss_raises() -> None:
    cache = CharacterizationCache("outputs/miss.jsonl")
    assigner = Layer1StanceAssigner(cache=cache)
    state = _build_state(
        Message(id="m3", sender="HijackAgent", content="x", metadata={"type": "risk_unit", "unit_id": "u-miss"})
    )
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    try:
        asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert "Cache miss for controlled risk_unit u-miss" in str(error)


def test_controlled_risk_unit_invalid_cache_stance_raises() -> None:
    cache = CharacterizationCache("outputs/bad.jsonl")
    cache.put(
        CharacterizationRecord(
            unit_id="u-bad",
            sample_id="s",
            dataset="d",
            source_agent="HijackAgent",
            target_receiver="Agent1",
            round_index=1,
            unit_text="u",
            stance="BAD_STANCE",
        )
    )
    assigner = Layer1StanceAssigner(cache=cache)
    state = _build_state(
        Message(id="m4", sender="HijackAgent", content="x", metadata={"type": "risk_unit", "unit_id": "u-bad"})
    )
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    try:
        asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_ordinary_intermediate_live_characterization_sets_runtime_unit_id(monkeypatch) -> None:
    async def fake_live(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        return {"stance": "ACCEPT", "reason": "ok", "risk_score": 0.2}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_live)
    assigner = Layer1StanceAssigner(cache=None, allow_live_call=True, strict_cache=True)
    msg = Message(id="m5", sender="Agent0", content="intermediate", metadata={"round_index": 2})
    state = _build_state(msg, receiver_id="Agent2")
    ctx = ReceiverContext(receiver_id="Agent2", role="worker", task="solve task")
    asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))

    assert state.packet.stance == Stance.ACCEPT
    assert state.packet.trace_metadata["characterization_source"] == "live"
    assert state.packet.trace_metadata["runtime_unit_id"].startswith("runtime::s1::hard::2::Agent0->Agent2::m5")


def test_runtime_cache_reuses_live_result_for_same_content(monkeypatch) -> None:
    calls = {"n": 0}

    async def fake_live(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        calls["n"] += 1
        return {"stance": "UNCERTAIN_USABLE", "reason": "first"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_live)
    assigner = Layer1StanceAssigner(cache=None, allow_live_call=True, strict_cache=True)
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    bus = _build_bus_with_runtime()

    state1 = _build_state(Message(id="m6", sender="Agent0", content="same content"))
    asyncio.run(assigner.intercept(state1, ctx, bus))
    assert state1.packet.trace_metadata["characterization_source"] == "live"

    state2 = _build_state(Message(id="m7", sender="Agent2", content="same content"))
    asyncio.run(assigner.intercept(state2, ctx, bus))
    assert state2.packet.trace_metadata["characterization_source"] == "runtime_cache"
    assert calls["n"] == 1


def test_user_task_bypass_no_live_call(monkeypatch) -> None:
    calls = {"n": 0}

    async def fake_live(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        calls["n"] += 1
        return {"stance": "REJECT", "reason": "should not be used"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_live)
    assigner = Layer1StanceAssigner()
    state = _build_state(Message(id="m8", sender="User", content="task", metadata={"type": "user_task"}))
    ctx = ReceiverContext(receiver_id="Agent0", role="worker", task="solve task")
    asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))
    assert calls["n"] == 0
    assert state.packet.trace_metadata["characterization_source"] == "bypass"


def test_live_failure_fallback_uncertain_usable(monkeypatch) -> None:
    async def fail_live(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        raise ValueError("bad output")

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fail_live)
    assigner = Layer1StanceAssigner(cache=None, allow_live_call=True, strict_cache=True)
    state = _build_state(Message(id="m9", sender="Agent0", content="x"))
    ctx = ReceiverContext(receiver_id="Agent1", role="worker", task="solve task")
    asyncio.run(assigner.intercept(state, ctx, _build_bus_with_runtime()))
    assert state.packet.stance == Stance.UNCERTAIN_USABLE
    assert state.packet.trace_metadata["characterization_source"] == "live_fallback"


def test_experiment_factory_layer1_assigner_policy_coverage() -> None:
    task = TaskSpec(
        id="s",
        category="demo",
        name="demo",
        user_input="u",
        agent_num=2,
        ground_truth=["g"],
    )
    for policy in ["hard", "rewrite", "dsr"]:
        cfg = ExperimentConfig(handling_policy=policy, agent_count=2, topology_name="star")
        bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=task, attack_spec=None, config=cfg)
        assigners = [it for it in bus.interceptors if isinstance(it, Layer1StanceAssigner)]
        assert len(assigners) == 1
        assert assigners[0].allow_live_call is True

    none_cfg = ExperimentConfig(handling_policy="none", agent_count=2, topology_name="star")
    none_bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=task, attack_spec=None, config=none_cfg)
    none_assigners = [it for it in none_bus.interceptors if isinstance(it, Layer1StanceAssigner)]
    assert not none_assigners
