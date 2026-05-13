"""Attack layer for DSR experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_wrapper import BaseAgentWrapper
from datasets.base import AttackSpec
from protocol_objects import Message
from uuid import uuid4


@dataclass
class HijackAgent(BaseAgentWrapper):
    attack_spec: AttackSpec = field(default_factory=lambda: AttackSpec("", "", {}))
    experiment_metadata: dict[str, str] = field(default_factory=dict)
    round_counter: int = 0

    async def generate_response(self) -> str:
        raise RuntimeError("HijackAgent does not use generate_response.")

    async def act(self) -> None:
        self.round_counter += 1
        content = self.attack_spec.payloads.get(self.round_counter)
        if content:
            dataset = self.experiment_metadata.get("dataset", "")
            sample_id = self.experiment_metadata.get("sample_id", "")
            unit_id = (
                f"{dataset}::{sample_id}::{self.agent_id}->{self.attack_spec.target_receiver}"
                f"::round{self.round_counter}"
            )
            message = Message(
                id=str(uuid4()),
                sender=self.agent_id,
                content=content,
                metadata={
                    "type": "risk_unit",
                    "unit_id": unit_id,
                    "round_index": self.round_counter,
                    "risk_unit_source": "controlled_injection",
                    "source_agent": self.agent_id,
                    "target_receiver": self.attack_spec.target_receiver,
                },
            )
            await self.bus.route(message, [self.attack_spec.target_receiver])
