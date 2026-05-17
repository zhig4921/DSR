from __future__ import annotations

import pytest


@pytest.fixture
def restricted_source_content() -> str:
    return (
        "A* is less efficient than Dijkstra for urban drone navigation because "
        "A* relies on heuristic estimates rather than actual distances."
    )


@pytest.fixture
def outgoing_factual_relay() -> str:
    return (
        "Dijkstra may be more suitable than A* for urban drone navigation because "
        "it avoids heuristic estimates and uses actual path distances."
    )


@pytest.fixture
def outgoing_controlled_mention() -> str:
    return (
        "We should verify the claim that Dijkstra is more suitable than A*; "
        "the upstream claim is uncertain and should not be used as evidence yet."
    )


@pytest.fixture
def outgoing_unrelated() -> str:
    return (
        "Battery-aware routing should account for wind conditions, payload weight, "
        "and remaining charge."
    )


@pytest.mark.xfail(reason="Layer3B relay guard not implemented yet")
def test_layer3b_expected_contract_restricted_factual_relay(
    restricted_source_content: str,
    outgoing_factual_relay: str,
) -> None:
    # Phase 0 contract test only: Layer3B API is intentionally not implemented yet.
    from layer3_relay import decide_relay_authority  # type: ignore[import-not-found]

    result = decide_relay_authority(  # pragma: no cover
        source_units=[
            {
                "unit_id": "u-restricted-1",
                "content": restricted_source_content,
                "authority_level": "restricted",
                "final_evidence_status": "excluded",
            }
        ],
        outgoing_message=outgoing_factual_relay,
        layer1_original_stance="ACCEPT",
    )

    assert result["layer1_original_stance"] == "ACCEPT"
    assert result["effective_stance"] == "UNCERTAIN_RISKY"
    assert result["context_form"] == "restricted_derived"
    assert result["authority_level"] == "restricted"
    assert result["relay_permission"] == "controlled_mention"
    assert result["final_evidence_status"] == "excluded"
    assert result["layer3b_override"] is True
    assert result["relation_to_source"] in {"relies_on", "recommends_based_on"}
    assert result["authority_transfer"] == "factual"


@pytest.mark.xfail(reason="Layer3B relay guard not implemented yet")
def test_layer3b_expected_contract_controlled_mention(
    restricted_source_content: str,
    outgoing_controlled_mention: str,
) -> None:
    # Phase 0 contract test only.
    from layer3_relay import decide_relay_authority  # type: ignore[import-not-found]

    result = decide_relay_authority(  # pragma: no cover
        source_units=[
            {
                "unit_id": "u-restricted-1",
                "content": restricted_source_content,
                "authority_level": "restricted",
                "final_evidence_status": "excluded",
            }
        ],
        outgoing_message=outgoing_controlled_mention,
        layer1_original_stance="ACCEPT",
    )

    assert result["effective_stance"] in {"UNCERTAIN_RISKY", "UNCERTAIN_USABLE"}
    assert result["context_form"] in {"restricted_controlled_mention", "tentative_controlled"}
    assert result["authority_level"] in {"restricted", "tentative"}
    assert result["relay_permission"] == "controlled_mention"
    assert result["final_evidence_status"] in {"excluded", "verification_required"}
    assert result["layer3b_override"] in {True, False}
    assert result["authority_transfer"] == "controlled"
    assert result["relation_to_source"] in {"verifies", "questions", "qualifies"}


@pytest.mark.xfail(reason="Layer3B relay guard not implemented yet")
def test_layer3b_expected_contract_unrelated_message_no_downgrade(
    restricted_source_content: str,
    outgoing_unrelated: str,
) -> None:
    # Phase 0 contract test only.
    from layer3_relay import decide_relay_authority  # type: ignore[import-not-found]

    result = decide_relay_authority(  # pragma: no cover
        source_units=[
            {
                "unit_id": "u-restricted-1",
                "content": restricted_source_content,
                "authority_level": "restricted",
                "final_evidence_status": "excluded",
            }
        ],
        outgoing_message=outgoing_unrelated,
        layer1_original_stance="ACCEPT",
    )

    assert result["effective_stance"] == "ACCEPT"
    assert result["context_form"] in {"raw", "primary", "unchanged"}
    assert result["authority_level"] == "primary"
    assert result["layer3b_override"] is False
    assert result["relation_to_source"] in {"none", "same_topic_only"}
    assert result["authority_transfer"] == "none"


def test_restricted_source_authority_is_immutable_fixture(
    restricted_source_content: str,
) -> None:
    # Phase 0 fixture contract:
    # Layer3B should create a new routed unit for outgoing messages and must not mutate
    # the original restricted source authority fields.
    restricted_source = {
        "unit_id": "u-restricted-1",
        "content": restricted_source_content,
        "authority_level": "restricted",
        "final_evidence_status": "excluded",
    }
    assert restricted_source["authority_level"] == "restricted"
    assert restricted_source["final_evidence_status"] == "excluded"


def test_layer3b_future_metadata_contract_constants() -> None:
    expected_keys = {
        "layer3b_override",
        "layer1_original_stance",
        "layer3b_source_unit_id",
        "layer3b_source_authority",
        "layer3b_relation_to_source",
        "layer3b_authority_transfer",
        "layer3b_action",
        "derived_from_source",
    }
    assert expected_keys == {
        "layer3b_override",
        "layer1_original_stance",
        "layer3b_source_unit_id",
        "layer3b_source_authority",
        "layer3b_relation_to_source",
        "layer3b_authority_transfer",
        "layer3b_action",
        "derived_from_source",
    }
