from __future__ import annotations

import asyncio

from layer3_relay import (
    NoOpRelayRelationClassifier,
    RelayRelationClassifier,
    RelayRelationResult,
    RelaySource,
    StaticRelayRelationClassifier,
    decide_relay_for_outgoing,
    validate_relation_against_sources,
)
from protocol_objects import Stance


def _restricted_source() -> RelaySource:
    return RelaySource(
        source_unit_id="u-restricted",
        source_authority="restricted",
        content="A* is less efficient than Dijkstra.",
    )


def test_noop_classifier_does_not_downgrade() -> None:
    sources = [_restricted_source()]
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="normal content",
            sources=sources,
            classifier=NoOpRelayRelationClassifier(),
        )
    )
    assert decision.action == "pass_primary"
    assert decision.effective_stance == Stance.ACCEPT
    assert decision.authority_level == "primary"
    assert decision.metadata["layer3b_override"] is False


def test_static_restricted_factual_classifier_downgrades() -> None:
    sources = [_restricted_source()]
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u-restricted",
            source_authority="restricted",
            relation_to_source="recommends_based_on",
            authority_transfer="factual",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="use Dijkstra",
            sources=sources,
            classifier=classifier,
        )
    )
    assert decision.action == "restrict_derived"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_derived"
    assert decision.final_evidence_status == "excluded"
    assert decision.metadata["layer3b_override"] is True


def test_static_restricted_controlled_classifier_downgrades_to_controlled_mention() -> None:
    sources = [_restricted_source()]
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u-restricted",
            source_authority="restricted",
            relation_to_source="verifies",
            authority_transfer="controlled",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="verify claim",
            sources=sources,
            classifier=classifier,
        )
    )
    assert decision.action == "restrict_controlled_mention"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_controlled_mention"
    assert decision.authority_level == "restricted"


def test_classifier_source_authority_cannot_override_local_source_authority() -> None:
    sources = [RelaySource(source_unit_id="u1", source_authority="restricted", content="seed")]
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u1",
            source_authority="primary",
            relation_to_source="relies_on",
            authority_transfer="factual",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="use seed",
            sources=sources,
            classifier=classifier,
        )
    )
    assert decision.action == "restrict_derived"
    assert decision.metadata["layer3b_source_authority"] == "restricted"


def test_hallucinated_non_default_source_id_fails_closed() -> None:
    sources = [RelaySource(source_unit_id="u-real", source_authority="restricted", content="seed")]
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u-hallucinated",
            source_authority="restricted",
            relation_to_source="relies_on",
            authority_transfer="factual",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="use seed",
            sources=sources,
            classifier=classifier,
        )
    )
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.authority_level == "restricted"
    assert decision.final_evidence_status == "excluded"
    assert decision.metadata["layer3b_override"] is True


class _RaisingClassifier(RelayRelationClassifier):
    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        del outgoing_content, sources, task_context
        raise RuntimeError("boom")


def test_classifier_exception_fails_closed_with_restricted_source() -> None:
    sources = [_restricted_source()]
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="use seed",
            sources=sources,
            classifier=_RaisingClassifier(),
        )
    )
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.authority_level == "restricted"
    assert decision.action in {"restrict_controlled_mention", "pass_restricted"}
    assert decision.metadata["layer3b_override"] is True


def test_no_sources_follows_layer1() -> None:
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u-any",
            source_authority="restricted",
            relation_to_source="relies_on",
            authority_transfer="factual",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="...",
            sources=[],
            classifier=classifier,
        )
    )
    assert decision.action == "pass_primary"
    assert decision.effective_stance == Stance.ACCEPT


def test_tentative_factual_relation_becomes_tentative_derived() -> None:
    sources = [RelaySource(source_unit_id="u-t", source_authority="tentative", content="tentative")]
    classifier = StaticRelayRelationClassifier(
        RelayRelationResult(
            source_unit_id="u-t",
            source_authority="tentative",
            relation_to_source="relies_on",
            authority_transfer="factual",
            derived_from_source=True,
        )
    )
    decision = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content="based on tentative",
            sources=sources,
            classifier=classifier,
        )
    )
    assert decision.effective_stance == Stance.UNCERTAIN_USABLE
    assert decision.context_form == "tentative_derived"
    assert decision.final_evidence_status == "verification_required"


class RecordingClassifier(RelayRelationClassifier):
    def __init__(self) -> None:
        self.outgoing_content = ""
        self.sources: list[RelaySource] = []
        self.task_context = ""

    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        self.outgoing_content = outgoing_content
        self.sources = sources
        self.task_context = task_context
        return RelayRelationResult(
            source_unit_id="",
            source_authority="restricted",
            relation_to_source="none",
            authority_transfer="none",
            derived_from_source=False,
            reason="record",
        )


def test_classifier_receives_outgoing_content_and_sources() -> None:
    sources = [RelaySource(source_unit_id="u1", source_authority="restricted", content="seed")]
    classifier = RecordingClassifier()
    outgoing = "outgoing text"
    task_context = "task context"
    _ = asyncio.run(
        decide_relay_for_outgoing(
            layer1_original_stance=Stance.ACCEPT,
            outgoing_content=outgoing,
            sources=sources,
            classifier=classifier,
            task_context=task_context,
        )
    )
    assert classifier.outgoing_content == outgoing
    assert classifier.sources == sources
    assert classifier.task_context == task_context


def test_validate_relation_against_sources_preserves_noop_relation() -> None:
    sources = [RelaySource(source_unit_id="u1", source_authority="restricted", content="seed")]
    relation = RelayRelationResult(
        source_unit_id="",
        source_authority="restricted",
        relation_to_source="none",
        authority_transfer="none",
        derived_from_source=False,
        reason="noop",
    )
    validated = validate_relation_against_sources(relation, sources)
    assert validated.relation_to_source == "none"
    assert validated.authority_transfer == "none"
    assert validated.derived_from_source is False
