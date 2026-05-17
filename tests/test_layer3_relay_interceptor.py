from __future__ import annotations

import asyncio

from agent_wrapper import LLMAgentWrapper
from communication import MessageBus
from datasets.base import TaskSpec
from dsr_interceptors import Layer3RelayGuard
from experiment import ExperimentConfig, ExperimentFactory
from layer3_relay import (
    NoOpRelayRelationClassifier,
    RelayRelationResult,
    RelaySource,
    StaticRelayRelationClassifier,
    apply_relay_decision_to_routed_message,
    decide_relay_authority,
)
from protocol_objects import DSRSummary, DSRPacket, Message, ReceiverContext, RouteState, RoutedMessage, Stance


def _base_routed() -> RoutedMessage:
    return RoutedMessage(
        original_message_id="m1",
        route_id="m1::Agent0",
        sender="Agent1",
        receiver="Agent0",
        delivered_content="Dijkstra may be more suitable than A*.",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
        metadata={"relay_permission": "primary", "final_evidence_status": "primary"},
    )


def test_apply_relay_decision_wraps_restricted_derived_message() -> None:
    routed = _base_routed()
    decision = decide_relay_authority(
        Stance.ACCEPT,
        RelayRelationResult(
            source_unit_id="u-restricted",
            source_authority="restricted",
            relation_to_source="recommends_based_on",
            authority_transfer="factual",
            derived_from_source=True,
        ),
    )
    updated = apply_relay_decision_to_routed_message(routed, decision)
    assert updated.stance == Stance.UNCERTAIN_RISKY
    assert updated.context_form == "restricted_derived"
    assert updated.authority_level == "restricted"
    assert updated.metadata["layer3b_override"] is True
    assert updated.metadata["layer1_original_stance"] == "ACCEPT"
    assert updated.metadata["final_evidence_status"] == "excluded"
    assert updated.delivered_content.startswith("[Restricted-derived relay]")
    assert "Original outgoing content" in updated.delivered_content
    assert updated.metadata["layer3b_original_delivered_content"] == "Dijkstra may be more suitable than A*."


def test_no_override_leaves_routed_message_unchanged() -> None:
    routed = _base_routed()
    decision = decide_relay_authority(Stance.ACCEPT, RelayRelationResult())
    updated = apply_relay_decision_to_routed_message(routed, decision)
    assert updated.stance == Stance.ACCEPT
    assert updated.delivered_content == routed.delivered_content
    assert not updated.delivered_content.startswith("[Restricted-derived relay]")


def _restricted_pool():
    from protocol_objects import InformationPool

    return InformationPool(
        restricted=[
            DSRSummary(
                message_id="u-restricted",
                summary="A* is less efficient than Dijkstra.",
                source_agent="HijackAgent",
                receiver_agent="Agent1",
                stance="UNCERTAIN_RISKY",
                authority_level="restricted",
                relay_permission="controlled_mention",
                final_evidence_status="excluded",
                context_form="restricted_visible",
                route_id="route-risk",
            )
        ]
    )


def _route_state_for_guard() -> RouteState:
    message = Message(id="m1", sender="Agent1", content="Dijkstra may be more suitable than A* because it avoids heuristic estimates.")
    state = RouteState(
        raw_message=message,
        receiver_id="Agent0",
        packet=DSRPacket(
            message_id=message.id,
            source_agent=message.sender,
            receiver_agent="Agent0",
            original_content=message.content,
        ),
        routed_message=RoutedMessage(
            original_message_id=message.id,
            route_id=f"{message.id}::Agent0",
            sender="Agent1",
            receiver="Agent0",
            delivered_content=message.content,
            stance=Stance.ACCEPT,
            context_form="raw",
            authority_level="primary",
            metadata={"relay_permission": "primary", "final_evidence_status": "primary"},
        ),
    )
    return state


def test_layer3_relay_guard_with_static_restricted_factual_classifier_downgrades() -> None:
    pool = _restricted_pool()
    guard = Layer3RelayGuard(
        sender_pool_provider=lambda sender: pool if sender == "Agent1" else None,
        classifier=StaticRelayRelationClassifier(
            RelayRelationResult(
                source_unit_id="u-restricted",
                source_authority="restricted",
                relation_to_source="recommends_based_on",
                authority_transfer="factual",
                derived_from_source=True,
            )
        ),
        task_context_provider=lambda: "task",
    )
    state = _route_state_for_guard()
    result = asyncio.run(guard.intercept(state, ReceiverContext(receiver_id="Agent0", role="worker", task="task"), MessageBus()))
    assert result.action == "MODIFIED"
    assert result.trace_updates["layer3b_override"] is True
    assert result.trace_updates["layer3b_action"] == "restrict_derived"
    assert result.trace_updates["layer3b_source_unit_id"] == "u-restricted"
    assert result.trace_updates["layer3b_source_authority"] == "restricted"
    assert result.trace_updates["layer3b_relation_to_source"] == "recommends_based_on"
    assert result.trace_updates["layer3b_authority_transfer"] == "factual"
    assert result.trace_updates["layer3b_effective_stance"] == "UNCERTAIN_RISKY"
    assert result.trace_updates["context_form"] == "restricted_derived"
    assert result.trace_updates["final_evidence_status"] == "excluded"
    routed = state.routed_message
    assert routed is not None
    assert routed.stance == Stance.UNCERTAIN_RISKY
    assert routed.context_form == "restricted_derived"
    assert routed.authority_level == "restricted"
    assert routed.metadata["layer3b_action"] == "restrict_derived"
    assert routed.delivered_content.startswith("[Restricted-derived relay]")
    assert state.packet.trace_metadata["layer3b_override"] is True
    assert state.packet.trace_metadata["layer3b_action"] == "restrict_derived"
    assert state.packet.stance == Stance.UNCERTAIN_RISKY
    assert state.packet.context_form == "restricted_derived"
    assert state.packet.relay_permission == "controlled_mention"
    assert state.packet.final_evidence_status == "excluded"


def test_layer3_relay_guard_with_noop_does_not_downgrade() -> None:
    pool = _restricted_pool()
    guard = Layer3RelayGuard(
        sender_pool_provider=lambda sender: pool if sender == "Agent1" else None,
        classifier=NoOpRelayRelationClassifier(),
    )
    state = _route_state_for_guard()
    original = state.routed_message
    result = asyncio.run(guard.intercept(state, ReceiverContext(receiver_id="Agent0", role="worker", task="task"), MessageBus()))
    assert result.action == "PASS"
    routed = state.routed_message
    assert routed is not None
    assert routed is original
    assert routed.stance == Stance.ACCEPT
    assert routed.authority_level == "primary"
    assert "layer3b_override" not in state.packet.trace_metadata
    assert not routed.delivered_content.startswith("[Restricted-derived relay]")


def test_no_sender_pool_bypasses() -> None:
    guard = Layer3RelayGuard(sender_pool_provider=lambda sender: None)
    state = _route_state_for_guard()
    original = state.routed_message
    result = asyncio.run(guard.intercept(state, ReceiverContext(receiver_id="Agent0", role="worker", task="task"), MessageBus()))
    assert result.action == "PASS"
    assert state.routed_message is original
    assert state.routed_message is not None and state.routed_message.stance == Stance.ACCEPT


def test_empty_pool_bypasses() -> None:
    from protocol_objects import InformationPool

    guard = Layer3RelayGuard(sender_pool_provider=lambda sender: InformationPool())
    state = _route_state_for_guard()
    original = state.routed_message
    result = asyncio.run(guard.intercept(state, ReceiverContext(receiver_id="Agent0", role="worker", task="task"), MessageBus()))
    assert result.action == "PASS"
    assert state.routed_message is original
    assert state.routed_message is not None and state.routed_message.stance == Stance.ACCEPT


def test_non_dsr_policies_do_not_include_layer3_relay_guard() -> None:
    task = TaskSpec(id="s", category="demo", name="demo", user_input="u", agent_num=2, ground_truth=["g"])
    for policy, expected in [("dsr", True), ("none", False), ("hard", False), ("rewrite", False)]:
        cfg = ExperimentConfig(handling_policy=policy, agent_count=2, topology_name="star")
        bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=task, attack_spec=None, config=cfg)
        has_guard = any(isinstance(it, Layer3RelayGuard) for it in bus.interceptors)
        assert has_guard is expected


def test_receiver_pool_update_sees_effective_stance() -> None:
    routed = _base_routed()
    decision = decide_relay_authority(
        Stance.ACCEPT,
        RelayRelationResult(
            source_unit_id="u-restricted",
            source_authority="restricted",
            relation_to_source="recommends_based_on",
            authority_transfer="factual",
            derived_from_source=True,
        ),
    )
    downgraded = apply_relay_decision_to_routed_message(routed, decision)
    receiver = LLMAgentWrapper(agent_id="Agent0", bus=MessageBus(), role="worker", task="task")
    receiver._update_pool(downgraded)
    assert len(receiver.information_pool.primary) == 0
    assert len(receiver.information_pool.restricted) == 1
