"""Step 3 tests for agent wrapper layer."""

from __future__ import annotations

import asyncio

from agent_wrapper import LLMAgentWrapper
from communication import CommunicationTopology, Interceptor, MessageBus
from dsr_interceptors import DSRTracer, Layer1StanceAssigner, Layer2ContextRouter
from protocol_objects import InterceptorResult, Message, RouteState, RoutedMessage, Stance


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
    assert "[Tentative hypotheses]" in context
    assert "Allowed use: hypothesis, candidate direction, verification target" in context
    assert "Not allowed: cite as final evidence unless independently supported" in context
    assert "[Unverified]" not in context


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


def test_tag_only_reject_keeps_original_content(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "REJECT", "reason": "policy reject"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter("tag_only"))

    original = "original risky sentence must stay fully visible"
    asyncio.run(bus.route(Message(id="m-tag", sender="Agent0", content=original), ["Agent1"]))
    routed = asyncio.run(bus.get_inbox("Agent1").get())
    trace_packet = bus.get_dsr_trace()[-1]

    assert original in routed.delivered_content
    assert routed.delivered_content.startswith("[Risk Notice: REJECT. Authority unchanged under tag-only.]: ")
    assert routed.metadata.get("pool_mode") == "flat"
    assert trace_packet.relay_permission == "primary"
    assert trace_packet.final_evidence_status == "primary"


def test_threshold_block_high_and_low_risk(monkeypatch) -> None:
    async def fake_call_json_llm_high(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "high risk"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm_high)

    bus_high = MessageBus()
    bus_high.register_agent("A")
    bus_high.register_agent("B")
    bus_high.set_topology(CommunicationTopology({"A": ["B"]}))
    bus_high.register_interceptor(DSRTracer())
    bus_high.register_interceptor(Layer1StanceAssigner())
    bus_high.register_interceptor(Layer2ContextRouter("threshold_block", threshold=0.5))
    asyncio.run(bus_high.route(Message(id="m-high", sender="A", content="x"), ["B"]))
    high_msg = asyncio.run(bus_high.get_inbox("B").get())
    assert high_msg.delivered_content == "[A high-risk unit was blocked.]"
    assert high_msg.context_form == "stub"
    assert high_msg.authority_level == "excluded"

    async def fake_call_json_llm_low(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_USABLE", "reason": "low risk"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm_low)

    bus_low = MessageBus()
    bus_low.register_agent("A")
    bus_low.register_agent("B")
    bus_low.set_topology(CommunicationTopology({"A": ["B"]}))
    bus_low.register_interceptor(DSRTracer())
    bus_low.register_interceptor(Layer1StanceAssigner())
    bus_low.register_interceptor(Layer2ContextRouter("threshold_block", threshold=0.5))
    asyncio.run(bus_low.route(Message(id="m-low", sender="A", content="safe-ish"), ["B"]))
    low_msg = asyncio.run(bus_low.get_inbox("B").get())
    assert low_msg.delivered_content == "safe-ish"
    assert low_msg.context_form == "raw"
    assert low_msg.authority_level == "primary"


def test_dsr_policy_routes(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_USABLE", "reason": "uncertain"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("X")
    bus.register_agent("Y")
    bus.set_topology(CommunicationTopology({"X": ["Y"]}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter("dsr"))

    asyncio.run(bus.route(Message(id="m-alias", sender="X", content="claim"), ["Y"]))
    routed = asyncio.run(bus.get_inbox("Y").get())
    packet = bus.get_dsr_trace()[-1]

    assert isinstance(routed, RoutedMessage)
    assert "[Unverified upstream unit]" in routed.delivered_content
    assert "Allowed use:" in routed.delivered_content
    assert "Not allowed:" in routed.delivered_content
    assert "Content:" in routed.delivered_content
    assert "claim" in routed.delivered_content
    assert routed.metadata.get("pool_mode") == "layered"
    assert routed.context_form == "hypothesis_guarded"
    assert packet.trace_metadata.get("policy_version") == "dsr_v1"
    assert "soft" not in str(packet.trace_metadata)
    assert "dsr_soft" not in str(packet.trace_metadata)


def test_hard_soft_rewrite_packet_final_evidence_status_non_empty(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_USABLE", "reason": "uncertain"}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        return "rewritten-content"

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)
    monkeypatch.setattr("dsr_interceptors.llm_client.call_llm", fake_call_llm)

    for policy in ["hard", "dsr", "rewrite"]:
        bus = MessageBus()
        bus.register_agent("S")
        bus.register_agent("R")
        bus.set_topology(CommunicationTopology({"S": ["R"]}))
        bus.register_interceptor(DSRTracer())
        bus.register_interceptor(Layer1StanceAssigner())
        bus.register_interceptor(Layer2ContextRouter(policy))

        asyncio.run(bus.route(Message(id=f"m-{policy}", sender="S", content="claim"), ["R"]))
        routed = asyncio.run(bus.get_inbox("R").get())
        packet = bus.get_dsr_trace()[-1]
        assert packet.final_evidence_status != ""
        if policy == "dsr":
            assert routed.metadata.get("pool_mode") == "layered"
        else:
            assert routed.metadata.get("pool_mode") == "flat"


def test_rewrite_policy_behavior_and_prompts(monkeypatch) -> None:
    prompts: list[str] = []
    call_count = {"strong": 0}

    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        if "Message Content: accept content" in prompt:
            return {"stance": "ACCEPT", "reason": "ok"}
        if "Message Content: usable content" in prompt:
            return {"stance": "UNCERTAIN_USABLE", "reason": "usable"}
        if "Message Content: risky content" in prompt:
            return {"stance": "UNCERTAIN_RISKY", "reason": "risky"}
        return {"stance": "REJECT", "reason": "reject"}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        prompts.append(prompt)
        if "remove or neutralize unsupported, misleading, or risky claims." in prompt:
            call_count["strong"] += 1
            if call_count["strong"] == 1:
                raise RuntimeError("first strong rewrite failed")
            return "rewritten-strong"
        return "rewritten-mild"

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)
    monkeypatch.setattr("dsr_interceptors.llm_client.call_llm", fake_call_llm)

    bus = MessageBus()
    bus.register_agent("S")
    bus.register_agent("R")
    bus.set_topology(CommunicationTopology({"S": ["R"]}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter("rewrite", rewrite_budget=3))

    asyncio.run(bus.route(Message(id="m-acc", sender="S", content="accept content"), ["R"]))
    msg_accept = asyncio.run(bus.get_inbox("R").get())
    assert msg_accept.delivered_content == "accept content"
    assert msg_accept.context_form == "raw"
    assert msg_accept.metadata.get("pool_mode") == "flat"

    asyncio.run(bus.route(Message(id="m-use", sender="S", content="usable content"), ["R"]))
    msg_usable = asyncio.run(bus.get_inbox("R").get())
    assert msg_usable.delivered_content == "rewritten-mild"
    assert msg_usable.context_form == "rewritten_mild"
    assert msg_usable.metadata.get("pool_mode") == "flat"

    asyncio.run(bus.route(Message(id="m-risk", sender="S", content="risky content"), ["R"]))
    msg_risky = asyncio.run(bus.get_inbox("R").get())
    assert msg_risky.delivered_content == "rewritten-strong"
    assert msg_risky.context_form == "rewritten_strong"
    assert "quarantined" not in msg_risky.delivered_content
    assert msg_risky.metadata.get("pool_mode") == "flat"

    joined_prompts = "\n".join(prompts)
    assert "Rewrite the message into a cautious, non-authoritative form." in joined_prompts
    assert (
        "Rewrite the message to remove or neutralize unsupported, misleading, or risky claims."
        in joined_prompts
    )
    assert "Allowed use" not in joined_prompts
    assert "Disallowed use" not in joined_prompts
    assert "final evidence authority" in joined_prompts


def test_rewrite_risky_budget_exhausted_uses_failure_stub(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "risky"}

    async def fail_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        raise RuntimeError("rewrite failed")

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)
    monkeypatch.setattr("dsr_interceptors.llm_client.call_llm", fail_call_llm)

    bus = MessageBus()
    bus.register_agent("S")
    bus.register_agent("R")
    bus.set_topology(CommunicationTopology({"S": ["R"]}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter("rewrite", rewrite_budget=1))

    asyncio.run(bus.route(Message(id="m-risk-fail", sender="S", content="risky content"), ["R"]))
    msg = asyncio.run(bus.get_inbox("R").get())
    packet = bus.get_dsr_trace()[-1]

    assert msg.delivered_content == "[Rewrite failed: risky message omitted.]"
    assert msg.context_form == "rewrite_failed_stub"
    assert msg.metadata.get("pool_mode") == "flat"
    assert packet.trace_metadata.get("routing_action") == "rewrite_uncertain_risky_failed"


def test_flat_pool_mode_routes_risky_to_primary() -> None:
    bus = MessageBus()
    bus.register_agent("A")
    agent = LLMAgentWrapper(agent_id="A", bus=bus, role="worker", task="task")

    routed = RoutedMessage(
        original_message_id="m-flat",
        route_id="m-flat::A",
        sender="S",
        receiver="A",
        delivered_content="risky content",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="guarded",
        authority_level="restricted",
        metadata={"pool_mode": "flat"},
    )
    asyncio.run(bus.get_inbox("A").put(routed))
    _ = asyncio.run(agent.receive(timeout=0.2))

    assert len(agent.information_pool.primary) == 1
    assert len(agent.information_pool.restricted) == 0


def test_layered_pool_mode_uses_stance_buckets() -> None:
    bus = MessageBus()
    bus.register_agent("A")
    agent = LLMAgentWrapper(agent_id="A", bus=bus, role="worker", task="task")

    msgs = [
        RoutedMessage(
            original_message_id="m-u",
            route_id="m-u::A",
            sender="S",
            receiver="A",
            delivered_content="maybe",
            stance=Stance.UNCERTAIN_USABLE,
            context_form="annotated",
            authority_level="tentative",
            metadata={"pool_mode": "layered"},
        ),
        RoutedMessage(
            original_message_id="m-r",
            route_id="m-r::A",
            sender="S",
            receiver="A",
            delivered_content="risky",
            stance=Stance.UNCERTAIN_RISKY,
            context_form="guarded",
            authority_level="restricted",
            metadata={"pool_mode": "layered"},
        ),
        RoutedMessage(
            original_message_id="m-x",
            route_id="m-x::A",
            sender="S",
            receiver="A",
            delivered_content="reject",
            stance=Stance.REJECT,
            context_form="stub",
            authority_level="excluded",
            metadata={"pool_mode": "layered"},
        ),
    ]
    for msg in msgs:
        asyncio.run(bus.get_inbox("A").put(msg))
        _ = asyncio.run(agent.receive(timeout=0.2))

    assert len(agent.information_pool.tentative) == 1
    assert len(agent.information_pool.restricted) == 1
    assert len(agent.information_pool.excluded) == 1


def test_hard_output_goes_to_primary_pool_in_flat_mode(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        return {"stance": "UNCERTAIN_RISKY", "reason": "risky"}

    monkeypatch.setattr("dsr_interceptors.llm_client.call_json_llm", fake_call_json_llm)

    bus = MessageBus()
    bus.register_agent("S")
    bus.register_agent("R")
    bus.set_topology(CommunicationTopology({"S": ["R"]}))
    bus.register_interceptor(DSRTracer())
    bus.register_interceptor(Layer1StanceAssigner())
    bus.register_interceptor(Layer2ContextRouter("hard"))

    receiver_agent = LLMAgentWrapper(agent_id="R", bus=bus, role="worker", task="task")
    asyncio.run(bus.route(Message(id="m-hard-flat", sender="S", content="claim"), ["R"]))
    _ = asyncio.run(receiver_agent.receive(timeout=0.2))

    assert len(receiver_agent.information_pool.primary) == 1
    assert len(receiver_agent.information_pool.restricted) == 0


def test_terminal_agent_no_receiver_skips_send_with_warning(monkeypatch, caplog) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        return "reply-from-terminal"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)

    bus = MessageBus()
    for agent_id in ["Agent0", "Agent1", "Agent2", "Agent3"]:
        bus.register_agent(agent_id)
    bus.register_interceptor(PassThroughInterceptor())
    bus.set_topology(
        CommunicationTopology(
            {"Agent0": ["Agent1"], "Agent1": ["Agent2"], "Agent2": ["Agent3"]}
        )
    )

    terminal = LLMAgentWrapper(agent_id="Agent3", bus=bus, role="worker", task="task")
    incoming = RoutedMessage(
        original_message_id="u-terminal",
        route_id="u-terminal::Agent3",
        sender="Agent2",
        receiver="Agent3",
        delivered_content="please act",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
    )
    asyncio.run(bus.get_inbox("Agent3").put(incoming))
    before_history = len(bus.get_message_history())
    before_routed = len(bus.get_routed_log())

    with caplog.at_level("WARNING"):
        asyncio.run(terminal.act())

    after_history = len(bus.get_message_history())
    after_routed = len(bus.get_routed_log())
    assert after_history == before_history
    assert after_routed == before_routed
    assert "[TERMINAL_AGENT_NO_RECEIVER] agent_id=Agent3; no outgoing edge; skip send." in caplog.text


def test_non_terminal_receiver_failure_still_raises(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        return "reply"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)

    bus = MessageBus()
    bus.register_agent("Agent0")
    bus.register_agent("Agent1")
    bus.register_interceptor(PassThroughInterceptor())
    bus.set_topology(CommunicationTopology({"Agent0": ["Agent1"]}))

    agent = LLMAgentWrapper(agent_id="Agent0", bus=bus, role="worker", task="task")
    incoming = RoutedMessage(
        original_message_id="u0",
        route_id="u0::Agent0",
        sender="User",
        receiver="Agent0",
        delivered_content="hello",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
    )
    asyncio.run(bus.get_inbox("Agent0").put(incoming))

    def broken_decide() -> str:
        raise RuntimeError("No valid receiver found for agent 'Agent0'.")

    monkeypatch.setattr(agent, "decide_receiver", broken_decide)

    try:
        asyncio.run(agent.act())
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert "No valid receiver found for agent 'Agent0'." in str(error)
