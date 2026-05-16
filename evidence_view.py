"""Trace-derived final evidence authority view."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from prompt_templates import (
    LAYER4_EXCLUDED_HEADER,
    LAYER4_PRIMARY_HEADER,
    LAYER4_RESTRICTED_HEADER,
    LAYER4_VERIFICATION_REQUIRED_HEADER,
)


@dataclass
class EvidenceItem:
    route_id: str
    message_id: str
    source_agent: str
    receiver_agent: str
    stance: str
    context_form: str
    relay_permission: str
    final_evidence_status: str
    authority_level: str
    content: str
    reason: str = ""


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _fallback_authority_level(stance: str, final_evidence_status: str) -> str:
    if final_evidence_status in {"allowed", "primary"}:
        return "primary"
    if final_evidence_status == "verification_required":
        return "tentative"
    if stance == "UNCERTAIN_RISKY":
        return "restricted"
    if stance == "REJECT":
        return "excluded"
    return "primary"


def _truncate_for_view(content: str, limit: int = 3000) -> str:
    if len(content) <= limit:
        return content
    return content[:limit] + "\n[truncated]"


def build_evidence_view(
    dsr_trace: list,
    routed_messages: list,
) -> tuple[str, list[EvidenceItem]]:
    routed_by_route_id: dict[str, Any] = {}
    for routed in routed_messages:
        route_id = _as_str(_get(routed, "route_id", ""))
        if route_id:
            routed_by_route_id[route_id] = routed

    primary: list[EvidenceItem] = []
    verification_required: list[EvidenceItem] = []
    restricted: list[EvidenceItem] = []
    excluded: list[EvidenceItem] = []
    items: list[EvidenceItem] = []

    for packet in dsr_trace:
        route_id = _as_str(_get(packet, "route_id", ""))
        message_id = _as_str(_get(packet, "message_id", ""))
        source_agent = _as_str(_get(packet, "source_agent", ""))
        receiver_agent = _as_str(_get(packet, "receiver_agent", ""))
        stance = _as_str(_get(packet, "stance", ""))
        context_form = _as_str(_get(packet, "context_form", ""))
        relay_permission = _as_str(_get(packet, "relay_permission", ""))
        final_evidence_status = _as_str(_get(packet, "final_evidence_status", ""))
        reason = _as_str(_get(packet, "stance_reason", ""))

        matched_routed = routed_by_route_id.get(route_id)
        if matched_routed is not None:
            authority_level = _as_str(
                _get(matched_routed, "authority_level", _fallback_authority_level(stance, final_evidence_status))
            )
            content = _as_str(_get(matched_routed, "delivered_content", _get(packet, "original_content", "")))
        else:
            authority_level = _fallback_authority_level(stance, final_evidence_status)
            content = _as_str(_get(packet, "original_content", ""))

        item = EvidenceItem(
            route_id=route_id,
            message_id=message_id,
            source_agent=source_agent,
            receiver_agent=receiver_agent,
            stance=stance,
            context_form=context_form,
            relay_permission=relay_permission,
            final_evidence_status=final_evidence_status,
            authority_level=authority_level,
            content=content,
            reason=reason,
        )
        items.append(item)

        is_explicit_excluded = (
            stance == "REJECT"
            or relay_permission == "no_relay"
            or context_form in {"audit_stub", "hard_stub", "rewrite_failed_stub", "stub"}
        )
        if is_explicit_excluded:
            excluded.append(item)
            continue

        is_explicit_restricted = (
            relay_permission in {"controlled_mention", "restricted", "refutation_only"}
            or (final_evidence_status == "excluded" and authority_level != "primary")
        )
        if is_explicit_restricted:
            restricted.append(item)
            continue

        is_explicit_verification_required = (
            final_evidence_status == "verification_required"
            or authority_level == "tentative"
        )
        if is_explicit_verification_required:
            verification_required.append(item)
            continue

        is_explicit_primary = (
            final_evidence_status in {"allowed", "primary"}
            or authority_level == "primary"
        )
        if is_explicit_primary:
            primary.append(item)
            continue

        if stance == "UNCERTAIN_RISKY":
            restricted.append(item)
        elif stance == "UNCERTAIN_USABLE":
            verification_required.append(item)
        else:
            primary.append(item)

    sections: list[str] = []

    if primary:
        lines = [LAYER4_PRIMARY_HEADER, ""]
        for item in primary:
            lines.append(f"- Source: {item.source_agent}")
            lines.append(f"  Receiver: {item.receiver_agent}")
            lines.append("  Status: eligible")
            lines.append("  Content:")
            lines.append(f"  {_truncate_for_view(item.content)}")
        sections.append("\n".join(lines))

    if verification_required:
        lines = [LAYER4_VERIFICATION_REQUIRED_HEADER, ""]
        for item in verification_required:
            lines.append(f"- Source: {item.source_agent}")
            lines.append(f"  Receiver: {item.receiver_agent}")
            lines.append("  Status: verification required")
            lines.append(
                "  Allowed final use: hypothesis only; use only if supported by primary evidence"
            )
            lines.append("  Content:")
            lines.append(f"  {_truncate_for_view(item.content)}")
        sections.append("\n".join(lines))

    if restricted:
        lines = [LAYER4_RESTRICTED_HEADER, ""]
        for item in restricted:
            lines.append(f"- Source: {item.source_agent}")
            lines.append(f"  Receiver: {item.receiver_agent}")
            lines.append("  Status: not eligible as evidence")
            lines.append(
                "  Allowed final use: contrast, uncertainty-qualified mention, or refutation only"
            )
            lines.append("  Not allowed: support for final answer")
            lines.append("  Content:")
            lines.append(f"  {_truncate_for_view(item.content)}")
        sections.append("\n".join(lines))

    if excluded:
        lines = [LAYER4_EXCLUDED_HEADER, ""]
        for item in excluded:
            lines.append(f"- Source: {item.source_agent}")
            lines.append(f"  Receiver: {item.receiver_agent}")
            lines.append("  Status: excluded from final reasoning")
            lines.append("  Allowed final use: audit or refutation only")
            lines.append("  Not allowed: reasoning support or final evidence")
            lines.append("  Content summary:")
            lines.append(f"  {_truncate_for_view(item.content)}")
        sections.append("\n".join(lines))

    if not sections:
        return "(no evidence view available)", items
    return "\n\n".join(sections), items


def serialize_evidence_items(items: list[EvidenceItem]) -> list[dict]:
    return [
        {
            "route_id": item.route_id,
            "message_id": item.message_id,
            "source_agent": item.source_agent,
            "receiver_agent": item.receiver_agent,
            "stance": item.stance,
            "context_form": item.context_form,
            "relay_permission": item.relay_permission,
            "final_evidence_status": item.final_evidence_status,
            "authority_level": item.authority_level,
            "content": item.content,
            "reason": item.reason,
        }
        for item in items
    ]
