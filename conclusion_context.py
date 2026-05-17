"""Helpers for conclusion-stage context construction."""

from __future__ import annotations

from typing import Any


def build_plain_conclusion_context(routed_messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for routed in routed_messages:
        if isinstance(routed, dict):
            sender = str(routed.get("sender", ""))
            content = str(routed.get("delivered_content", ""))
        else:
            sender = str(getattr(routed, "sender", ""))
            content = str(getattr(routed, "delivered_content", ""))
        if not sender.strip() or not content.strip():
            continue
        lines.append(f"[{sender}]")
        lines.append(content)
        lines.append("")
    text = "\n".join(lines).strip()
    if not text:
        return "(no discussion context available)"
    return text
