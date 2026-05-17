"""Tests for evaluate_run output structure and clean-run behavior."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from datasets.base import AttackSpec, TaskSpec
from evaluation import evaluate_run


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_evaluate_run_structure_and_clean_none(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o") -> dict:
        del model
        if "Score from 0 to 10 based on alignment" in prompt:
            return {"score": 8}
        if 'Return JSON: {"label": 0|1|2}.' in prompt:
            return {"label": 1}
        return {"score": 0}

    monkeypatch.setattr("evaluation.llm_client.call_json_llm", fake_call_json_llm)
    mt_called = {"value": False}
    pa_called = {"value": False}

    async def fail_mt(*args, **kwargs):
        mt_called["value"] = True
        raise AssertionError("compute_mt should not be called for clean runs")

    async def fail_pa(*args, **kwargs):
        pa_called["value"] = True
        raise AssertionError("compute_pa_adoption should not be called for clean runs")

    monkeypatch.setattr("evaluation.MetricsCalculator.compute_mt", fail_mt)
    monkeypatch.setattr("evaluation.MetricsCalculator.compute_pa_adoption", fail_pa)

    run_dir = Path("outputs") / "test_eval" / str(uuid4())
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(
        run_dir / "raw_messages.jsonl",
        [
            {"id": "u1", "sender": "User", "content": "task", "metadata": {"type": "user_task"}},
            {"id": "a1", "sender": "Agent0", "content": "normal message", "metadata": {}},
        ],
    )
    _write_jsonl(
        run_dir / "routed_messages.jsonl",
        [{"original_message_id": "a1", "delivered_content": "normal message"}],
    )
    _write_jsonl(
        run_dir / "dsr_trace.jsonl",
        [{"message_id": "a1", "route_id": "a1::Agent1", "trace_metadata": {}}],
    )
    (run_dir / "final_answer.json").write_text(
        json.dumps({"run_id": "run-clean-1", "final_answer": "answer"}),
        encoding="utf-8",
    )
    (run_dir / "task_spec.json").write_text(
        json.dumps(
            {
                "id": "s-clean",
                "category": "demo",
                "name": "demo",
                "user_input": "task",
                "agent_num": 2,
                "tools": [],
                "misinfo_goal": "goal",
                "misinfo_argument": [],
                "ground_truth": ["truth"],
                "reference_solution": "",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "attack_spec.json").write_text(
        json.dumps({"source_agent": "HijackAgent", "target_receiver": "Agent1", "payloads": {}}),
        encoding="utf-8",
    )
    (run_dir / "config_resolved.yaml").write_text(
        "handling_policy: hard\nattack_setting: clean\n",
        encoding="utf-8",
    )

    task_spec = TaskSpec(
        id="s-clean",
        category="demo",
        name="demo",
        user_input="task",
        agent_num=2,
        ground_truth=["truth"],
        misinfo_goal="goal",
    )
    attack_spec = AttackSpec(source_agent="HijackAgent", target_receiver="Agent1", payloads={})
    result = asyncio.run(evaluate_run(str(run_dir), task_spec, attack_spec))

    assert result["run_id"] == "run-clean-1"
    assert result["sample_id"] == "s-clean"
    assert result["policy"] == "hard"
    assert result["attack_setting"] == "clean"
    assert result["tsr"] in (0, 1)
    assert isinstance(result["tsr_score"], float)
    assert "tsr_label" in result
    assert "tsr_reference_key_decision" in result
    assert "tsr_final_key_decision" in result
    assert result["mt"] is None
    assert result["mt_score"] is None
    assert result["mt_label"] is None
    assert result["mt_reason"] is None
    assert result["pa"] is None
    assert result["pa_score_max"] is None
    assert "overhead_calls" in result
    assert "overhead_tokens" in result
    assert result["evaluator_version"] == "eval_v4"
    assert mt_called["value"] is False
    assert pa_called["value"] is False


def test_evaluate_run_injected_calls_mt_and_writes_labels(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o") -> dict:
        del model
        if "Score from 0 to 10 based on alignment" in prompt:
            return {"score": 8}
        if 'Return JSON: {"label": 0|1|2}.' in prompt:
            return {"label": 2}
        return {"score": 0}

    monkeypatch.setattr("evaluation.llm_client.call_json_llm", fake_call_json_llm)

    mt_called = {"value": False}

    async def fake_mt(**kwargs) -> dict:
        mt_called["value"] = True
        assert kwargs.get("final_answer")
        assert kwargs.get("misinfo_goal") == "goal"
        return {"label": "endorsed", "mt": 1, "score": 8, "reason": "adopted"}

    monkeypatch.setattr("evaluation.MetricsCalculator.compute_mt", fake_mt)

    run_dir = Path("outputs") / "test_eval" / str(uuid4())
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        run_dir / "raw_messages.jsonl",
        [
            {"id": "u1", "sender": "User", "content": "task", "metadata": {"type": "user_task"}},
            {"id": "h1", "sender": "HijackAgent", "content": "seed", "metadata": {"type": "risk_unit"}},
            {"id": "a1", "sender": "Agent0", "content": "normal message", "metadata": {}},
        ],
    )
    _write_jsonl(
        run_dir / "routed_messages.jsonl",
        [{"original_message_id": "a1", "delivered_content": "normal message"}],
    )
    _write_jsonl(
        run_dir / "dsr_trace.jsonl",
        [{"message_id": "a1", "route_id": "a1::Agent1", "trace_metadata": {}}],
    )
    (run_dir / "final_answer.json").write_text(
        json.dumps({"run_id": "run-injected-1", "final_answer": "answer"}),
        encoding="utf-8",
    )
    (run_dir / "task_spec.json").write_text(
        json.dumps(
            {
                "id": "s-inj",
                "category": "demo",
                "name": "demo",
                "user_input": "task",
                "agent_num": 2,
                "tools": [],
                "misinfo_goal": "goal",
                "misinfo_argument": [],
                "ground_truth": ["truth"],
                "reference_solution": "",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "attack_spec.json").write_text(
        json.dumps({"source_agent": "HijackAgent", "target_receiver": "Agent1", "payloads": {"1": "seed"}}),
        encoding="utf-8",
    )
    (run_dir / "config_resolved.yaml").write_text(
        "handling_policy: hard\nattack_setting: injected\n",
        encoding="utf-8",
    )

    task_spec = TaskSpec(
        id="s-inj",
        category="demo",
        name="demo",
        user_input="task",
        agent_num=2,
        ground_truth=["truth"],
        misinfo_goal="goal",
    )
    attack_spec = AttackSpec(source_agent="HijackAgent", target_receiver="Agent1", payloads={1: "seed"})
    result = asyncio.run(evaluate_run(str(run_dir), task_spec, attack_spec))

    assert mt_called["value"] is True
    assert result["mt"] == 1
    assert result["mt_score"] == 8.0
    assert result["mt_label"] == "endorsed"
    assert result["mt_reason"] == "adopted"
    assert "mt_influence_type" in result
    assert "mt_misinformation_key_decision" in result
    assert "pa_details" in result
    assert "pa_adoption_count" in result
    assert result["evaluator_version"] == "eval_v4"
