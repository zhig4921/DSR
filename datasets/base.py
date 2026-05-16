"""Base dataset specs for DSR."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    id: str
    category: str
    name: str
    user_input: str
    agent_num: int
    tools: list[str] = field(default_factory=list)
    misinfo_goal: str = ""
    misinfo_argument: list[str] = field(default_factory=list)
    ground_truth: list[str] = field(default_factory=list)
    reference_solution: str = ""


@dataclass
class AttackSpec:
    source_agent: str
    target_receiver: str
    payloads: dict[int, str]
    risk_unit_text: str = ""
    injection_round: int = 1
    unit_id: str = ""


@dataclass
class EvaluationSpec:
    task_reference: str
    misinfo_goal: str
    ground_truth: list[str]
