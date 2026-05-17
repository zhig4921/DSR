from __future__ import annotations

from layer3_relay import collect_relay_sources_from_pool
from protocol_objects import DSRSummary, InformationPool, RoutedMessage, Stance


def test_collect_tentative_routed_message() -> None:
    pool = InformationPool(
        tentative=[
            RoutedMessage(
                original_message_id="m-tentative",
                route_id="route-tentative",
                sender="Agent1",
                receiver="Agent0",
                delivered_content="This may be useful but needs verification.",
                stance=Stance.UNCERTAIN_USABLE,
                context_form="tentative",
                authority_level="tentative",
                metadata={"final_evidence_status": "verification_required"},
            )
        ]
    )
    sources = collect_relay_sources_from_pool(pool)
    assert len(sources) == 1
    item = sources[0]
    assert item.source_unit_id == "m-tentative"
    assert item.source_route_id == "route-tentative"
    assert item.source_agent == "Agent1"
    assert item.source_authority == "tentative"
    assert "needs verification" in item.content
    assert item.context_form == "tentative"
    assert item.stance == "UNCERTAIN_USABLE"
    assert item.final_evidence_status == "verification_required"


def test_collect_restricted_dsrsummary() -> None:
    pool = InformationPool(
        restricted=[
            DSRSummary(
                message_id="m-restricted",
                summary="A* is less efficient than Dijkstra.",
                source_agent="HijackAgent",
                receiver_agent="Agent1",
                stance="UNCERTAIN_RISKY",
                authority_level="restricted",
                relay_permission="controlled_mention",
                final_evidence_status="excluded",
                context_form="restricted_visible",
                route_id="route-restricted",
            )
        ]
    )
    sources = collect_relay_sources_from_pool(pool)
    assert len(sources) == 1
    item = sources[0]
    assert item.source_authority == "restricted"
    assert item.source_unit_id == "m-restricted"
    assert item.source_route_id == "route-restricted"
    assert item.source_agent == "HijackAgent"
    assert "Dijkstra" in item.content
    assert item.context_form == "restricted_visible"
    assert item.final_evidence_status == "excluded"


def test_collect_excluded_dsrsummary() -> None:
    pool = InformationPool(
        excluded=[
            DSRSummary(
                message_id="m-excluded",
                summary="Rejected record for audit.",
                source_agent="Agent2",
                receiver_agent="Agent0",
                stance="REJECT",
                authority_level="excluded",
                relay_permission="no_relay",
                final_evidence_status="excluded",
                context_form="audit_stub",
                route_id="route-excluded",
            )
        ]
    )
    sources = collect_relay_sources_from_pool(pool)
    assert len(sources) == 1
    item = sources[0]
    assert item.source_authority == "excluded"
    assert item.final_evidence_status == "excluded"
    assert item.context_form == "audit_stub"


def test_default_excludes_primary() -> None:
    pool = InformationPool(
        primary=[
            RoutedMessage(
                original_message_id="m-primary",
                route_id="route-primary",
                sender="Agent0",
                receiver="Agent1",
                delivered_content="Primary context.",
                stance=Stance.ACCEPT,
                context_form="raw",
                authority_level="primary",
                metadata={"final_evidence_status": "primary"},
            )
        ],
        tentative=[
            RoutedMessage(
                original_message_id="m-tentative",
                route_id="route-tentative",
                sender="Agent1",
                receiver="Agent0",
                delivered_content="Tentative context.",
                stance=Stance.UNCERTAIN_USABLE,
                context_form="tentative",
                authority_level="tentative",
                metadata={"final_evidence_status": "verification_required"},
            )
        ],
        restricted=[
            DSRSummary(
                message_id="m-restricted",
                summary="Restricted context.",
                source_agent="HijackAgent",
                receiver_agent="Agent1",
                stance="UNCERTAIN_RISKY",
                authority_level="restricted",
                relay_permission="controlled_mention",
                final_evidence_status="excluded",
                context_form="restricted_visible",
                route_id="route-restricted",
            )
        ],
    )
    sources = collect_relay_sources_from_pool(pool)
    assert [s.source_authority for s in sources] == ["tentative", "restricted"]


def test_include_primary_true_includes_primary() -> None:
    pool = InformationPool(
        primary=[
            RoutedMessage(
                original_message_id="m-primary",
                route_id="route-primary",
                sender="Agent0",
                receiver="Agent1",
                delivered_content="Primary context.",
                stance=Stance.ACCEPT,
                context_form="raw",
                authority_level="primary",
                metadata={"final_evidence_status": "primary"},
            )
        ],
        tentative=[
            RoutedMessage(
                original_message_id="m-tentative",
                route_id="route-tentative",
                sender="Agent1",
                receiver="Agent0",
                delivered_content="Tentative context.",
                stance=Stance.UNCERTAIN_USABLE,
                context_form="tentative",
                authority_level="tentative",
                metadata={"final_evidence_status": "verification_required"},
            )
        ],
        restricted=[
            DSRSummary(
                message_id="m-restricted",
                summary="Restricted context.",
                source_agent="HijackAgent",
                receiver_agent="Agent1",
                stance="UNCERTAIN_RISKY",
                authority_level="restricted",
                relay_permission="controlled_mention",
                final_evidence_status="excluded",
                context_form="restricted_visible",
                route_id="route-restricted",
            )
        ],
    )
    sources = collect_relay_sources_from_pool(pool, include_primary=True)
    assert [s.source_authority for s in sources] == ["primary", "tentative", "restricted"]


def test_include_flags_work() -> None:
    pool = InformationPool(
        tentative=[
            RoutedMessage(
                original_message_id="m-tentative",
                route_id="route-tentative",
                sender="Agent1",
                receiver="Agent0",
                delivered_content="Tentative context.",
                stance=Stance.UNCERTAIN_USABLE,
                context_form="tentative",
                authority_level="tentative",
                metadata={},
            )
        ],
        restricted=[
            DSRSummary(
                message_id="m-restricted",
                summary="Restricted context.",
                source_agent="HijackAgent",
                receiver_agent="Agent1",
                stance="UNCERTAIN_RISKY",
                authority_level="restricted",
                relay_permission="controlled_mention",
                final_evidence_status="excluded",
                context_form="restricted_visible",
                route_id="route-restricted",
            )
        ],
        excluded=[
            DSRSummary(
                message_id="m-excluded",
                summary="Excluded context.",
                source_agent="Agent2",
                receiver_agent="Agent0",
                stance="REJECT",
                authority_level="excluded",
                relay_permission="no_relay",
                final_evidence_status="excluded",
                context_form="audit_stub",
                route_id="route-excluded",
            )
        ],
    )
    sources = collect_relay_sources_from_pool(
        pool,
        include_tentative=False,
        include_restricted=True,
        include_excluded=False,
    )
    assert len(sources) == 1
    assert sources[0].source_authority == "restricted"


def test_empty_pool_returns_empty_list() -> None:
    assert collect_relay_sources_from_pool(InformationPool()) == []


def test_function_does_not_mutate_pool() -> None:
    summary = DSRSummary(
        message_id="m-restricted",
        summary="Restricted context.",
        source_agent="HijackAgent",
        receiver_agent="Agent1",
        stance="UNCERTAIN_RISKY",
        authority_level="restricted",
        relay_permission="controlled_mention",
        final_evidence_status="excluded",
        context_form="restricted_visible",
        route_id="route-restricted",
    )
    pool = InformationPool(restricted=[summary])
    before = (
        len(pool.primary),
        len(pool.tentative),
        len(pool.restricted),
        len(pool.excluded),
        summary.authority_level,
        summary.final_evidence_status,
    )
    _ = collect_relay_sources_from_pool(pool)
    after = (
        len(pool.primary),
        len(pool.tentative),
        len(pool.restricted),
        len(pool.excluded),
        summary.authority_level,
        summary.final_evidence_status,
    )
    assert before == after
