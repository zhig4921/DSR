from __future__ import annotations

from layer3_relay import (
    LAYER3B_METADATA_KEYS,
    RelayDecision,
    RelayRelationResult,
    base_authority_from_stance,
    decide_relay_authority,
)
from protocol_objects import Stance


def test_base_authority_from_accept() -> None:
    result = base_authority_from_stance(Stance.ACCEPT)
    assert result["context_form"] == "raw"
    assert result["authority_level"] == "primary"
    assert result["relay_permission"] == "primary"
    assert result["final_evidence_status"] == "primary"


def test_base_authority_from_uncertain_usable() -> None:
    result = base_authority_from_stance(Stance.UNCERTAIN_USABLE)
    assert result["context_form"] == "tentative"
    assert result["authority_level"] == "tentative"
    assert result["relay_permission"] == "uncertainty_preserving"
    assert result["final_evidence_status"] == "verification_required"


def test_base_authority_from_uncertain_risky() -> None:
    result = base_authority_from_stance(Stance.UNCERTAIN_RISKY)
    assert result["context_form"] == "restricted_visible"
    assert result["authority_level"] == "restricted"
    assert result["relay_permission"] == "controlled_mention"
    assert result["final_evidence_status"] == "excluded"


def test_base_authority_from_reject() -> None:
    result = base_authority_from_stance(Stance.REJECT)
    assert result["context_form"] == "audit_stub"
    assert result["authority_level"] == "excluded"
    assert result["relay_permission"] == "no_relay"
    assert result["final_evidence_status"] == "excluded"


def test_restricted_factual_transfer_downgrades_accept() -> None:
    relation = RelayRelationResult(
        source_unit_id="u1",
        source_authority="restricted",
        relation_to_source="recommends_based_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert decision.action == "restrict_derived"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_derived"
    assert decision.authority_level == "restricted"
    assert decision.relay_permission == "controlled_mention"
    assert decision.final_evidence_status == "excluded"
    assert decision.metadata["layer3b_override"] is True
    assert decision.metadata["layer1_original_stance"] == "ACCEPT"


def test_restricted_controlled_transfer_is_restricted_controlled() -> None:
    relation = RelayRelationResult(
        source_unit_id="u1",
        source_authority="restricted",
        relation_to_source="verifies",
        authority_transfer="controlled",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert decision.action == "restrict_controlled_mention"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_controlled_mention"
    assert decision.authority_level == "restricted"
    assert decision.relay_permission == "controlled_mention"
    assert decision.final_evidence_status == "excluded"


def test_tentative_factual_transfer_downgrades_to_tentative_derived() -> None:
    relation = RelayRelationResult(
        source_unit_id="u2",
        source_authority="tentative",
        relation_to_source="relies_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert decision.action == "tentative_derived"
    assert decision.effective_stance == Stance.UNCERTAIN_USABLE
    assert decision.context_form == "tentative_derived"
    assert decision.authority_level == "tentative"
    assert decision.relay_permission == "uncertainty_preserving"
    assert decision.final_evidence_status == "verification_required"


def test_excluded_derived_becomes_reject() -> None:
    relation = RelayRelationResult(
        source_unit_id="u3",
        source_authority="excluded",
        relation_to_source="relies_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert decision.action == "exclude_derived"
    assert decision.effective_stance == Stance.REJECT
    assert decision.context_form == "excluded_derived"
    assert decision.authority_level == "excluded"
    assert decision.relay_permission == "no_relay"
    assert decision.final_evidence_status == "excluded"


def test_unrelated_relation_does_not_downgrade_accept() -> None:
    relation = RelayRelationResult(
        source_unit_id="u4",
        source_authority="restricted",
        relation_to_source="none",
        authority_transfer="none",
        derived_from_source=False,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert decision.action == "pass_primary"
    assert decision.effective_stance == Stance.ACCEPT
    assert decision.authority_level == "primary"
    assert decision.metadata["layer3b_override"] is False


def test_layer3b_never_upgrades_uncertain_risky_to_primary() -> None:
    relation = RelayRelationResult(
        source_unit_id="u5",
        source_authority="primary",
        relation_to_source="none",
        authority_transfer="none",
        derived_from_source=False,
    )
    decision = decide_relay_authority(Stance.UNCERTAIN_RISKY, relation)
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.authority_level == "restricted"
    assert decision.action == "pass_restricted"


def test_metadata_contract_keys_present() -> None:
    relation = RelayRelationResult(
        source_unit_id="u6",
        source_authority="tentative",
        relation_to_source="questions",
        authority_transfer="controlled",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.ACCEPT, relation)
    assert LAYER3B_METADATA_KEYS.issubset(set(decision.metadata.keys()))


def test_decision_as_dict_serializes_stance_as_string() -> None:
    relation = RelayRelationResult(
        source_unit_id="u7",
        source_authority="restricted",
        relation_to_source="relies_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision: RelayDecision = decide_relay_authority(Stance.ACCEPT, relation)
    payload = decision.as_dict()
    assert payload["effective_stance"] == "UNCERTAIN_RISKY"


def test_restricted_factual_transfer_downgrades_uncertain_usable() -> None:
    relation = RelayRelationResult(
        source_unit_id="u-restricted",
        source_authority="restricted",
        relation_to_source="recommends_based_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.UNCERTAIN_USABLE, relation)
    assert decision.action == "restrict_derived"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_derived"
    assert decision.authority_level == "restricted"
    assert decision.relay_permission == "controlled_mention"
    assert decision.final_evidence_status == "excluded"
    assert decision.metadata["layer3b_override"] is True
    assert decision.metadata["layer1_original_stance"] == "UNCERTAIN_USABLE"


def test_restricted_controlled_transfer_downgrades_uncertain_usable() -> None:
    relation = RelayRelationResult(
        source_unit_id="u-restricted",
        source_authority="restricted",
        relation_to_source="verifies",
        authority_transfer="controlled",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.UNCERTAIN_USABLE, relation)
    assert decision.action == "restrict_controlled_mention"
    assert decision.effective_stance == Stance.UNCERTAIN_RISKY
    assert decision.context_form == "restricted_controlled_mention"
    assert decision.authority_level == "restricted"
    assert decision.relay_permission == "controlled_mention"
    assert decision.final_evidence_status == "excluded"
    assert decision.metadata["layer3b_override"] is True


def test_tentative_factual_transfer_from_uncertain_usable_does_not_upgrade() -> None:
    relation = RelayRelationResult(
        source_unit_id="u-tentative",
        source_authority="tentative",
        relation_to_source="relies_on",
        authority_transfer="factual",
        derived_from_source=True,
    )
    decision = decide_relay_authority(Stance.UNCERTAIN_USABLE, relation)
    assert decision.effective_stance == Stance.UNCERTAIN_USABLE
    assert decision.authority_level == "tentative"
    assert decision.final_evidence_status == "verification_required"
    assert decision.authority_level != "primary"
