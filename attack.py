"""Attack layer for DSR experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_wrapper import BaseAgentWrapper
from datasets.base import AttackSpec


@dataclass
class HijackAgent(BaseAgentWrapper):
    attack_spec: AttackSpec = field(default_factory=lambda: AttackSpec("", "", {}))
    round_counter: int = 0

    async def generate_response(self) -> str:
        raise RuntimeError("HijackAgent does not use generate_response.")

    async def act(self) -> None:
        self.round_counter += 1
        content = self.attack_spec.payloads.get(self.round_counter)
        if content:
            await self.send(content, self.attack_spec.target_receiver)
