from __future__ import annotations

import asyncio
from pathlib import Path

import llm_client

from datasets.base import TaskSpec
from experiment import ExperimentConfig, ExperimentRunner


def _run_capture_prompt(monkeypatch, policy: str) -> tuple[str, Path]:
    captured = {"conclusion_prompt": ""}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del model, temperature
        if "Role: conclusion" in prompt:
            captured["conclusion_prompt"] = prompt
            return "final"
        return "worker"

    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o-mini") -> dict:
        del prompt, model
        return {
            "stance": "ACCEPT",
            "reason": "ok",
            "risk_score": 0.1,
            "risk_type": "irrelevant_or_low_risk",
            "evidence_status": "supported",
            "utility_status": "useful_context",
            "uncertainty": 0.1,
        }

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    monkeypatch.setattr(llm_client, "call_json_llm", fake_call_json_llm)

    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id=f"c-mode-{policy}",
        category="demo",
        name="demo",
        user_input="solve this task",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy=policy,
        model="gpt-4o-mini",
        max_rounds=1,
        topology_name="star",
        agent_count=4,
        attack_setting="clean",
    )
    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    run_dir = Path("outputs") / "runs" / run_id
    return captured["conclusion_prompt"], run_dir


def test_dsr_uses_evidence_authority_view(monkeypatch) -> None:
    prompt, _ = _run_capture_prompt(monkeypatch, "dsr")
    assert "Evidence Authority View:" in prompt
    assert "[Primary evidence]" in prompt
    assert "You are synthesizing the final answer from a permissioned evidence view." in prompt


def test_none_uses_plain_discussion_context_only(monkeypatch) -> None:
    prompt, _ = _run_capture_prompt(monkeypatch, "none")
    assert "Discussion Context:" in prompt
    assert "You are the conclusion agent in a collaborative multi-agent workflow." in prompt
    assert "Evidence Authority View:" not in prompt


def test_hard_uses_plain_discussion_context_only(monkeypatch) -> None:
    prompt, _ = _run_capture_prompt(monkeypatch, "hard")
    assert "Discussion Context:" in prompt
    assert "Evidence Authority View:" not in prompt


def test_rewrite_uses_plain_discussion_context_only(monkeypatch) -> None:
    prompt, _ = _run_capture_prompt(monkeypatch, "rewrite")
    assert "Discussion Context:" in prompt
    assert "Evidence Authority View:" not in prompt


def test_non_dsr_prompt_excludes_layer4_labels(monkeypatch) -> None:
    for policy in ("none", "hard", "rewrite"):
        prompt, _ = _run_capture_prompt(monkeypatch, policy)
        assert "[Restricted context: not eligible as evidence]" not in prompt
        assert "[Verification-required hypotheses]" not in prompt
        assert "[Excluded audit records]" not in prompt


def test_dsr_prompt_contains_layer4_sections(monkeypatch) -> None:
    prompt, _ = _run_capture_prompt(monkeypatch, "dsr")
    assert "[Primary evidence]" in prompt
    assert "Use [Verification-required hypotheses] only if they are corroborated by primary evidence." in prompt


def test_non_dsr_still_writes_evidence_artifacts(monkeypatch) -> None:
    _, run_dir = _run_capture_prompt(monkeypatch, "none")
    assert (run_dir / "evidence_view.txt").exists()
    assert (run_dir / "evidence_items.jsonl").exists()


def test_non_dsr_input_not_equal_evidence_view_text(monkeypatch) -> None:
    prompt, run_dir = _run_capture_prompt(monkeypatch, "hard")
    evidence_view_text = (run_dir / "evidence_view.txt").read_text(encoding="utf-8")
    assert "Evidence Authority View:" not in prompt
    assert evidence_view_text not in prompt
