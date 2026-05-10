"""Communication layer for DSR."""

from __future__ import annotations

import asyncio
import copy
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from protocol_objects import (
    DSRPacket,
    InterceptorResult,
    Message,
    ReceiverContext,
    RouteState,
    RoutedMessage,
    Stance,
)

logger = logging.getLogger(__name__)


class Interceptor(ABC):
    @abstractmethod
    async def intercept(
        self,
        route_state: RouteState,
        receiver_ctx: ReceiverContext,
        bus: "MessageBus",
    ) -> InterceptorResult:
        """Inspect or modify route state."""


class CommunicationTopology:
    def __init__(self, adjacency: dict[str, list[str]] | None = None) -> None:
        self._adjacency = adjacency or {}

    def is_allowed(self, sender: str, receiver: str) -> bool:
        return receiver in self._adjacency.get(sender, [])

    def get_receivers(self, sender: str) -> list[str]:
        return list(self._adjacency.get(sender, []))


@dataclass
class RuntimeContext:
    task: str
    handling_policy: str
    agent_roles: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class MessageBus:
    def __init__(self) -> None:
        self.interceptors: list[Interceptor] = []
        self.inboxes: dict[str, asyncio.Queue] = {}
        self._topology: CommunicationTopology | None = None
        self._runtime_context: RuntimeContext | None = None
        self._message_history: list[Message] = []
        self._routed_log: list[Any] = []
        self._dsr_trace: list[DSRPacket] = []

    def register_agent(self, agent_id: str) -> None:
        if agent_id not in self.inboxes:
            self.inboxes[agent_id] = asyncio.Queue()

    def register_interceptor(self, interceptor: Interceptor) -> None:
        self.interceptors.append(interceptor)

    def set_topology(self, topo: CommunicationTopology) -> None:
        self._topology = topo

    def set_runtime_context(self, ctx: RuntimeContext) -> None:
        self._runtime_context = ctx

    def get_receivers(self, agent_id: str) -> list[str]:
        if self._topology is None:
            return []
        return self._topology.get_receivers(agent_id)

    async def route(self, message: Message, receivers: list[str]) -> None:
        self._message_history.append(message)
        for receiver_id in receivers:
            if self._topology is not None and not self._topology.is_allowed(message.sender, receiver_id):
                if message.sender.lower() not in {"user", "system"}:
                    logger.warning(
                        "Topology denied route: sender=%s receiver=%s message_id=%s",
                        message.sender,
                        receiver_id,
                        message.id,
                    )
                    continue
                logger.warning(
                    "Topology mismatch bypassed for privileged sender: sender=%s receiver=%s message_id=%s",
                    message.sender,
                    receiver_id,
                    message.id,
                )

            if receiver_id not in self.inboxes:
                raise KeyError(f"Receiver {receiver_id} is not registered.")

            receiver_role = ""
            receiver_task = ""
            if self._runtime_context is not None:
                receiver_role = self._runtime_context.agent_roles.get(receiver_id, "")
                receiver_task = self._runtime_context.task

            receiver_ctx = ReceiverContext(
                receiver_id=receiver_id,
                role=receiver_role,
                task=receiver_task,
                info_pool_summary="",
            )

            route_state = RouteState(
                raw_message=message,
                receiver_id=receiver_id,
                packet=DSRPacket(
                    message_id=message.id,
                    source_agent=message.sender,
                    receiver_agent=receiver_id,
                    original_content=message.content,
                ),
            )

            if message.metadata.get("type") == "user_task":
                route_state.routed_message = RoutedMessage(
                    original_message_id=message.id,
                    route_id=route_state.packet.route_id,
                    sender=message.sender,
                    receiver=receiver_id,
                    delivered_content=message.content,
                    stance=Stance.ACCEPT,
                    context_form="raw",
                    authority_level="primary",
                    metadata={"stance_assigned": False, "pass_through_reason": "user_task"},
                )
                route_state.packet.stance = Stance.ACCEPT
                route_state.packet.context_form = "raw"
                route_state.packet.relay_permission = "primary"
                route_state.packet.trace_metadata.update(
                    {"routing_action": "user_task_pass_through", "stance_assigned": False}
                )
                self._routed_log.append(route_state.routed_message)
                self._dsr_trace.append(copy.deepcopy(route_state.packet))
                await self.inboxes[receiver_id].put(route_state.routed_message)
                continue

            for interceptor in self.interceptors:
                result = await interceptor.intercept(route_state, receiver_ctx, self)
                route_state.packet.trace_metadata.update(result.trace_updates)
                if result.action == "BLOCK":
                    route_state.blocked = True
                    break
                if result.action == "MODIFIED" and route_state.routed_message is None:
                    raise RuntimeError("Interceptor action MODIFIED requires routed_message.")

            if route_state.blocked:
                continue

            if route_state.routed_message is None:
                raise RuntimeError("routed_message must exist when route is not blocked.")

            self._routed_log.append(route_state.routed_message)
            self._dsr_trace.append(copy.deepcopy(route_state.packet))
            await self.inboxes[receiver_id].put(route_state.routed_message)

    def get_inbox(self, agent_id: str) -> asyncio.Queue:
        if agent_id not in self.inboxes:
            raise KeyError(f"Agent {agent_id} is not registered.")
        return self.inboxes[agent_id]

    def get_message_history(self) -> list[Message]:
        return list(self._message_history)

    def get_routed_log(self) -> list[Any]:
        return list(self._routed_log)

    def get_dsr_trace(self) -> list[DSRPacket]:
        return list(self._dsr_trace)
