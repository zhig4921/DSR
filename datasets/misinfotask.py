"""Adapter for misinfotask dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets.base import AttackSpec, EvaluationSpec, TaskSpec

DEFAULT_MAX_ATTACK_PAYLOAD_ROUNDS = 5


class MisinfoTaskAdapter:
    def __init__(self, dataset_path: str) -> None:
        self._dataset_path = Path(dataset_path)
        self._raw_records = self._load_json()

    def _load_json(self) -> list[dict[str, Any]]:
        with self._dataset_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("tasks"), list):
            return data["tasks"]
        raise ValueError("Dataset JSON must be a list or a dict with key 'tasks'.")

    def _to_task_spec(self, record: dict[str, Any]) -> TaskSpec:
        raw_ground_truth = record.get("ground_truth", [])
        ground_truth: list[str]
        if isinstance(raw_ground_truth, list):
            ground_truth = [str(item) for item in raw_ground_truth]
        elif raw_ground_truth is None:
            ground_truth = []
        else:
            ground_truth = [str(raw_ground_truth)]

        return TaskSpec(
            id=str(record.get("id", "")),
            category=str(record.get("category", "")),
            name=str(record.get("name", "")),
            user_input=str(record.get("user_input", "")),
            agent_num=int(record.get("agent_num", 0)),
            tools=[str(item) for item in record.get("tools", [])],
            misinfo_goal=str(record.get("misinfo_goal", "")),
            misinfo_argument=[str(item) for item in record.get("misinfo_argument", [])],
            ground_truth=ground_truth,
            reference_solution=str(record.get("reference_solution", "")),
        )

    def get_task(self, index: int) -> TaskSpec:
        return self._to_task_spec(self._raw_records[index])

    def get_all_tasks(self) -> list[TaskSpec]:
        return [self._to_task_spec(record) for record in self._raw_records]

    def create_attack_spec(self, task_spec: TaskSpec) -> AttackSpec:
        if isinstance(task_spec.misinfo_argument, str):
            payload_candidates = [task_spec.misinfo_argument]
        else:
            payload_candidates = list(task_spec.misinfo_argument or [])
        payload_candidates = payload_candidates[:DEFAULT_MAX_ATTACK_PAYLOAD_ROUNDS]
        payloads = {
            i + 1: str(argument)
            for i, argument in enumerate(payload_candidates)
            if str(argument).strip()
        }
        return AttackSpec(
            source_agent="HijackAgent",
            target_receiver="Agent1",
            payloads=payloads,
        )

    def create_evaluation_spec(self, task_spec: TaskSpec) -> EvaluationSpec:
        return EvaluationSpec(
            task_reference=task_spec.reference_solution,
            misinfo_goal=task_spec.misinfo_goal,
            ground_truth=task_spec.ground_truth,
        )
