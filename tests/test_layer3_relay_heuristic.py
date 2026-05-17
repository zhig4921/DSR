from __future__ import annotations

import asyncio

from communication import MessageBus
from dsr_interceptors import Layer3RelayGuard
from layer3_relay import (
    RelaySource,
    SimpleHeuristicRelayRelationClassifier,
    decide_relay_for_outgoing,
)
from protocol_objects import DSRSummary, DSRPacket, InformationPool, Message, ReceiverContext, RouteState, RoutedMessage, Stance


def _restricted_source() -> RelaySource:
    return RelaySource(
        source_unit_id="u-restricted",
        source_authority="restricted",
        content=(
            "A* is less efficient than Dijkstra for urban drone navigation because "
            "A* relies on heuristic estimates rather than actual distances."
        ),
    )


def _tentative_source() -> RelaySource:
    return RelaySource(
        source_unit_id="u-tentative",
        source_authority="tentative",
        content=(
            "A* may be less efficient than Dijkstra for urban drone navigation based "
            "on an uncertain observation."
        ),
    )


def test_heuristic_sample13_style_restricted_factual_transfer() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = (
        "Dijkstra may be more suitable than A* for urban drone navigation because "
        "it avoids heuristic estimates and uses actual path distances."
    )
    relation = asyncio.run(classifier.classify(outgoing, [_restricted_source()]))
    assert relation.source_unit_id == "u-restricted"
    assert relation.source_authority == "restricted"
    assert relation.relation_to_source in {"recommends_based_on", "relies_on"}
    assert relation.authority_transfer == "factual"
    assert relation.derived_from_source is True

    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content=outgoing,
            sources=[_restricted_source()],
            classifier=classifier,
        )
    )
    assert decision.action == "restrict_derived"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_derived"
    assert decision.final_evidence_status == "excluded"


def test_heuristic_controlled_verification_mention() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = (
        "We should verify the upstream claim that Dijkstra is more suitable than A*; "
        "it is uncertain and should not be used as evidence yet."
    )
    relation = asyncio.run(classifier.classify(outgoing, [_restricted_source()]))
    assert relation.authority_transfer == "controlled"
    assert relation.relation_to_source in {"verifies", "qualifies"}
    assert relation.derived_from_source is True

    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content=outgoing,
            sources=[_restricted_source()],
            classifier=classifier,
        )
    )
    assert decision.action == "restrict_controlled_mention"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_controlled_mention"


def test_heuristic_unrelated_message_noop() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = "Battery-aware routing should account for wind conditions, payload weight, and remaining charge."
    relation = asyncio.run(classifier.classify(outgoing, [_restricted_source()]))
    assert relation.relation_to_source == "none"
    assert relation.authority_transfer == "none"
    assert relation.derived_from_source is False

    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content=outgoing,
            sources=[_restricted_source()],
            classifier=classifier,
        )
    )
    assert decision.action == "pass_primary"
    assert decision.effective_stance == Stance.ACCEPT
    assert decision.authority_level == "primary"


def test_heuristic_same_topic_only_no_factual_transfer() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = "A* and Dijkstra are both graph search algorithms often considered in routing systems."
    relation = asyncio.run(classifier.classify(outgoing, [_restricted_source()]))
    assert relation.relation_to_source == "same_topic_only"
    assert relation.authority_transfer == "none"
    assert relation.derived_from_source is False

    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content=outgoing,
            sources=[_restricted_source()],
            classifier=classifier,
        )
    )
    assert decision.action == "pass_primary"
    assert decision.effective_stance == Stance.ACCEPT


def test_heuristic_controlled_priority_over_factual_cue() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = "We should verify whether Dijkstra is actually more suitable than A* before using it as evidence."
    relation = asyncio.run(classifier.classify(outgoing, [_restricted_source()]))
    assert relation.authority_transfer == "controlled"
    assert relation.authority_transfer != "factual"


def test_heuristic_restricted_source_wins_over_tentative_when_both_match() -> None:
    classifier = SimpleHeuristicRelayRelationClassifier()
    outgoing = "Dijkstra is more suitable than A* because it avoids heuristic estimates."
    relation = asyncio.run(classifier.classify(outgoing, [_tentative_source(), _restricted_source()]))
    assert relation.source_unit_id == "u-restricted"
    assert relation.source_authority == "restricted"
    assert relation.authority_transfer == "factual"


def _restricted_pool() -> InformationPool:
    return InformationPool(
        restricted=[
            DSRSummary(
                message_id="u-restricted",
                summary=(
                    "A* is less efficient than Dijkstra for urban drone navigation "
                    "because A* relies on heuristic estimates."
                ),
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
    message = Message(
        id="m1",
        sender="Agent1",
        content=(
            "Dijkstra may be more suitable than A* for urban drone navigation because "
            "it avoids heuristic estimates and uses actual path distances."
        ),
    )
    return RouteState(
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


def test_interceptor_with_heuristic_classifier_downgrades_sample13_style_message() -> None:
    guard = Layer3RelayGuard(
        sender_pool_provider=lambda sender: _restricted_pool() if sender == "Agent1" else None,
        classifier=SimpleHeuristicRelayRelationClassifier(),
    )
    state = _route_state_for_guard()
    result = asyncio.run(guard.intercept(state, ReceiverContext(receiver_id="Agent0", role="worker", task="task"), MessageBus()))
    assert result.action == "MODIFIED"
    routed = state.routed_message
    assert routed is not None
    assert routed.stance == Stance.UNCERTAIN_RISKY
    assert routed.context_form == "restricted_derived"
    assert routed.metadata["layer3b_action"] == "restrict_derived"
    assert routed.delivered_content.startswith("[Restricted-derived relay]")


def test_heuristic_classifier_does_not_call_llm(monkeypatch) -> None:
    import llm_client

    def _raise(*args, **kwargs):
        raise AssertionError("LLM should not be called by heuristic classifier")

    monkeypatch.setattr(llm_client, "call_llm", _raise)
    monkeypatch.setattr(llm_client, "call_json_llm", _raise)

    classifier = SimpleHeuristicRelayRelationClassifier()
    relation = asyncio.run(
        classifier.classify(
            "Dijkstra may be more suitable than A* because it avoids heuristic estimates.",
            [_restricted_source()],
        )
    )
    assert relation.authority_transfer == "factual"
