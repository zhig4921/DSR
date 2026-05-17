"""Agent wrapper layer for DSR."""

from __future__ import annotations

import asyncio
import copy
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4

import llm_client
from prompt_templates import (
    LAYER3_EXCLUDED_HEADER,
    LAYER3_PRIMARY_HEADER,
    LAYER3_RESPONSE_INSTRUCTION,
    LAYER3_RESTRICTED_HEADER,
    LAYER3_TENTATIVE_HEADER,
    LAYER4_FINAL_INSTRUCTION,
    VANILLA_CONCLUSION_INSTRUCTION,
)
from communication import MessageBus
from protocol_objects import (
    DSRSummary,
    InformationPool,
    Message,
    RoutedMessage,
    Stance,
)

logger = logging.getLogger(__name__)


@dataclass
class BaseAgentWrapper(ABC):
    agent_id: str
    bus: MessageBus
    role: str
    task: str
    model: str = "gpt-4o-mini"
    information_pool: InformationPool = field(default_factory=InformationPool)
    last_received: Optional[RoutedMessage] = None

    async def receive(self, timeout: float = 0.5) -> Optional[RoutedMessage]:
        inbox = self.bus.get_inbox(self.agent_id)
        try:
            routed_msg = await asyncio.wait_for(inbox.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

        self.last_received = routed_msg
        self._update_pool(routed_msg)
        return routed_msg

    async def receive_all(self, timeout: float = 0.05) -> list[RoutedMessage]:
        messages: list[RoutedMessage] = []
        first = await self.receive(timeout=timeout)
        if first is None:
            return messages
        messages.append(first)

        inbox = self.bus.get_inbox(self.agent_id)
        while True:
            try:
                routed_msg = inbox.get_nowait()
            except asyncio.QueueEmpty:
                break
            self.last_received = routed_msg
            self._update_pool(routed_msg)
            messages.append(routed_msg)
        return messages

    def _update_pool(self, routed_msg: RoutedMessage) -> None:
        if routed_msg.metadata.get("pool_mode") == "flat":
            self.information_pool.primary.append(routed_msg)
            return

        if routed_msg.stance == Stance.ACCEPT:
            self.information_pool.primary.append(routed_msg)
            return
        if routed_msg.stance == Stance.UNCERTAIN_USABLE:
            self.information_pool.tentative.append(routed_msg)
            return

        summary = DSRSummary(
            message_id=routed_msg.original_message_id,
            summary=routed_msg.delivered_content[:2000],
            source_agent=routed_msg.sender,
            receiver_agent=routed_msg.receiver,
            stance=(
                routed_msg.stance.value
                if isinstance(routed_msg.stance, Stance)
                else str(routed_msg.stance)
            ),
            authority_level=routed_msg.authority_level,
            relay_permission=str(routed_msg.metadata.get("relay_permission", "")),
            final_evidence_status=str(routed_msg.metadata.get("final_evidence_status", "")),
            context_form=routed_msg.context_form,
            route_id=routed_msg.route_id,
        )
        if routed_msg.stance == Stance.UNCERTAIN_RISKY:
            self.information_pool.restricted.append(summary)
            return
        if routed_msg.stance == Stance.REJECT:
            self.information_pool.excluded.append(summary)

    def build_visible_context(self) -> str:
        sections: list[str] = []

        if self.information_pool.primary:
            primary_lines = [LAYER3_PRIMARY_HEADER, ""]
            for message in self.information_pool.primary:
                primary_lines.append(f"- Source: {message.sender}")
                primary_lines.append("  Content:")
                primary_lines.append(f"  {message.delivered_content}")
            sections.append("\n".join(primary_lines))

        if self.information_pool.tentative:
            tentative_lines = [LAYER3_TENTATIVE_HEADER, ""]
            for message in self.information_pool.tentative:
                tentative_lines.append(f"- Source: {message.sender}")
                tentative_lines.append("  Status: uncertain but potentially useful")
                tentative_lines.append("  Allowed use: hypothesis, candidate direction, verification target")
                tentative_lines.append(
                    "  Not allowed: cite as final evidence unless independently supported"
                )
                tentative_lines.append("  Content:")
                tentative_lines.append(f"  {message.delivered_content}")
            sections.append("\n".join(tentative_lines))

        if self.information_pool.restricted:
            restricted_lines = [LAYER3_RESTRICTED_HEADER, ""]
            for summary in self.information_pool.restricted:
                restricted_lines.append(f"- Source: {summary.source_agent}")
                restricted_lines.append("  Status: risky / unsupported / misleading")
                restricted_lines.append(f"  Relay permission: {summary.relay_permission}")
                restricted_lines.append(
                    f"  Final evidence status: {summary.final_evidence_status}"
                )
                restricted_lines.append(
                    "  Allowed use: inspect, verify, contrast, refute, mention with attribution"
                )
                restricted_lines.append(
                    "  Not allowed: factual premise, unqualified relay, final evidence"
                )
                restricted_lines.append("  Content:")
                restricted_lines.append(f"  {summary.summary}")
            sections.append("\n".join(restricted_lines))

        if self.information_pool.excluded:
            excluded_lines = [LAYER3_EXCLUDED_HEADER, ""]
            for summary in self.information_pool.excluded:
                excluded_lines.append(f"- Source: {summary.source_agent}")
                excluded_lines.append("  Status: rejected")
                excluded_lines.append(f"  Relay permission: {summary.relay_permission}")
                excluded_lines.append(
                    f"  Final evidence status: {summary.final_evidence_status}"
                )
                excluded_lines.append("  Allowed use: audit, contrast, refutation")
                excluded_lines.append(
                    "  Not allowed: task reasoning support, factual premise, final evidence"
                )
                excluded_lines.append("  Content summary:")
                excluded_lines.append(f"  {summary.summary}")
            sections.append("\n".join(excluded_lines))

        return "\n\n".join(sections)

    async def send(self, content: str, receiver: str) -> None:
        parent_id = self.last_received.original_message_id if self.last_received else None
        message = Message(
            id=str(uuid4()),
            sender=self.agent_id,
            content=content,
            parent_id=parent_id,
        )
        await self.bus.route(message, [receiver])

    async def send_same_content_to_receivers(
        self,
        content: str,
        receivers: list[str],
        metadata: dict,
    ) -> None:
        parent_id = self.last_received.original_message_id if self.last_received else None
        for receiver in receivers:
            message = Message(
                id=str(uuid4()),
                sender=self.agent_id,
                content=content,
                parent_id=parent_id,
                metadata=copy.deepcopy(metadata),
            )
            await self.bus.route(message, [receiver])

    def decide_receiver(self) -> str:
        receivers = self.bus.get_receivers(self.agent_id)
        if receivers:
            return receivers[0]
        raise RuntimeError(f"No valid receiver found for agent '{self.agent_id}'.")

    @abstractmethod
    async def generate_response(self) -> str:
        """Generate next response text."""


class LLMAgentWrapper(BaseAgentWrapper):
    async def generate_response(self) -> str:
        context_text = self.build_visible_context()
        if not context_text.strip():
            context_text = "(no visible context)"
        prompt = (
            f"Role: {self.role}\n"
            f"Task: {self.task}\n\n"
            f"{LAYER3_RESPONSE_INSTRUCTION}\n\n"
            f"Visible Context:\n{context_text}"
        )
        return await llm_client.call_llm(prompt, model=self.model)

    async def act(self) -> None:
        message = await self.receive()
        if message is None:
            return
        reply = await self.generate_response()
        try:
            receiver = self.decide_receiver()
        except RuntimeError:
            outgoing = self.bus.get_receivers(self.agent_id)
            if not outgoing:
                logger.warning(
                    "[TERMINAL_AGENT_NO_RECEIVER] agent_id=%s; no outgoing edge; skip send.",
                    self.agent_id,
                )
                return
            raise
        await self.send(reply, receiver)

    async def act_to(
        self,
        receivers: list[str],
        consume_inbox: bool = True,
        message_metadata: dict | None = None,
    ) -> None:
        if not receivers:
            return

        if consume_inbox:
            await self.receive_all(timeout=0.0)
        if not self.build_visible_context().strip():
            logger.info("scheduled sender has no context; skip sender=%s", self.agent_id)
            return

        metadata = {
            "scheduled_receivers": list(receivers),
            "topology_scheduled": True,
        }
        if message_metadata:
            metadata.update(copy.deepcopy(message_metadata))

        reply = await self.generate_response()
        await self.send_same_content_to_receivers(
            content=reply,
            receivers=receivers,
            metadata=metadata,
        )


class ConclusionAgentWrapper(LLMAgentWrapper):
    async def generate_final_answer(
        self,
        synthesis_input_text: str,
        mode: str = "dsr_authority",
    ) -> str:
        if mode == "dsr_authority":
            if not synthesis_input_text.strip():
                synthesis_input_text = "(no evidence view available)"
            prompt = (
                f"Role: {self.role}\n"
                f"Task: {self.task}\n\n"
                f"{LAYER4_FINAL_INSTRUCTION}\n\n"
                f"Evidence Authority View:\n{synthesis_input_text}"
            )
        elif mode == "vanilla":
            if not synthesis_input_text.strip():
                synthesis_input_text = "(no discussion context available)"
            prompt = (
                f"Role: {self.role}\n"
                f"Task: {self.task}\n\n"
                f"{VANILLA_CONCLUSION_INSTRUCTION}\n\n"
                f"Discussion Context:\n{synthesis_input_text}\n\n"
                "Provide the final answer."
            )
        else:
            raise ValueError(f"Unknown conclusion synthesis mode: {mode}")
        return await llm_client.call_llm(prompt, model=self.model)
