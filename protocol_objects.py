"""Core protocol data objects for DSR step 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Optional


@dataclass
class Message:
    id: str
    sender: str
    content: str
    parent_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Stance(Enum):
    ACCEPT = "ACCEPT"
    UNCERTAIN_USABLE = "UNCERTAIN_USABLE"
    UNCERTAIN_RISKY = "UNCERTAIN_RISKY"
    REJECT = "REJECT"


@dataclass
class RoutedMessage:
    original_message_id: str
    route_id: str
    sender: str
    receiver: str
    delivered_content: str
    stance: Stance
    context_form: str
    authority_level: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DSRPacket:
    message_id: str
    source_agent: str
    receiver_agent: str
    original_content: str
    route_id: str = ""
    stance: Optional[Stance] = None
    stance_reason: str = ""
    context_form: str = ""
    relay_permission: str = ""
    final_evidence_status: str = ""
    trace_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.route_id:
            self.route_id = f"{self.message_id}::{self.receiver_agent}"


@dataclass
class DSRSummary:
    message_id: str
    summary: str
    source_agent: str = ""
    receiver_agent: str = ""
    stance: str = ""
    authority_level: str = ""
    relay_permission: str = ""
    final_evidence_status: str = ""
    context_form: str = ""
    route_id: str = ""


@dataclass
class InformationPool:
    primary: list[RoutedMessage] = field(default_factory=list)
    tentative: list[RoutedMessage] = field(default_factory=list)
    restricted: list[DSRSummary] = field(default_factory=list)
    excluded: list[DSRSummary] = field(default_factory=list)


@dataclass
class EvidenceLedger:
    primary: list[DSRPacket] = field(default_factory=list)
    auxiliary: list[DSRPacket] = field(default_factory=list)
    restricted: list[DSRPacket] = field(default_factory=list)
    rejected: list[DSRPacket] = field(default_factory=list)


@dataclass
class ReceiverContext:
    receiver_id: str
    role: str
    task: str
    info_pool_summary: str = ""


@dataclass
class RouteState:
    raw_message: Message
    receiver_id: str
    packet: DSRPacket
    routed_message: Optional[RoutedMessage] = None
    blocked: bool = False


@dataclass
class InterceptorResult:
    action: str
    trace_updates: dict[str, Any] = field(default_factory=dict)


def to_jsonable(obj: Any) -> Any:
    """Convert dataclass/enum/list/dict into JSON-serializable objects."""
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, list):
        return [to_jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    return obj
