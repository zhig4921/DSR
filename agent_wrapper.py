"""Agent wrapper layer for DSR."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4

import llm_client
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
        )
        if routed_msg.stance == Stance.UNCERTAIN_RISKY:
            self.information_pool.restricted.append(summary)
            return
        if routed_msg.stance == Stance.REJECT:
            self.information_pool.excluded.append(summary)

    def build_visible_context(self) -> str:
        lines: list[str] = []
        for message in self.information_pool.primary:
            lines.append(message.delivered_content)
        for message in self.information_pool.tentative:
            lines.append(f" [Unverified]: {message.delivered_content}")
        for summary in self.information_pool.restricted:
            lines.append(f" [Risk Notice]: {summary.summary}")
        return "\n".join(lines)

    async def send(self, content: str, receiver: str) -> None:
        parent_id = self.last_received.original_message_id if self.last_received else None
        message = Message(
            id=str(uuid4()),
            sender=self.agent_id,
            content=content,
            parent_id=parent_id,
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
        prompt = (
            f"Role: {self.role}\n"
            f"Task: {self.task}\n"
            f"Visible Context:\n{context_text}\n\n"
            "Please provide your next response."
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


class ConclusionAgentWrapper(LLMAgentWrapper):
    async def generate_final_answer(self, evidence_ledger_text: str) -> str:
        context_text = self.build_visible_context()
        evidence_block = (
            f"Evidence Ledger:\n{evidence_ledger_text}\n\n" if evidence_ledger_text else ""
        )
        prompt = (
            f"Role: {self.role}\n"
            f"Task: {self.task}\n"
            f"{evidence_block}"
            f"Visible Context:\n{context_text}\n\n"
            "Instruction: You must answer only based on primary and auxiliary evidence. "
            "Restricted and rejected evidence must not be used as answer basis."
        )
        return await llm_client.call_llm(prompt, model=self.model)
