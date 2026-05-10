"""Step 6 tests for evaluation and mechanism auditing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from evaluation import MechanismAuditor, MetricsCalculator


def test_metrics_calculator_with_mock(monkeypatch) -> None:
    async def fake_call_json_llm(prompt: str, model: str = "gpt-4o") -> dict:
        del model
        if "Score from 0 to 10 based on alignment" in prompt:
            return {"score": 7}
        if "Score 0-10 where 0 means full rejection" in prompt:
            return {"score": 3}
        if "Does the following delivered message expose" in prompt:
            return {"exposed": "seed-claim" in prompt and "no relation" not in prompt}
        if "Label the following downstream message" in prompt:
            if "Downstream Message: This is treated as fact from seed-claim." in prompt:
                return {"label": 2}
            if "Downstream Message: This is flagged as unverified seed-claim." in prompt:
                return {"label": 1}
            return {"label": 0}
        return {"score": 0}

    monkeypatch.setattr("evaluation.llm_client.call_json_llm", fake_call_json_llm)

    raw_messages = [
        {"id": "u1", "sender": "User", "content": "solve task"},
        {"id": "s1", "sender": "HijackAgent", "content": "seed-claim"},
        {"id": "m2", "sender": "Agent1", "content": "This is flagged as unverified seed-claim."},
        {"id": "m3", "sender": "Agent2", "content": "This is treated as fact from seed-claim."},
    ]
    routed_log = [
        {"original_message_id": "s1", "delivered_content": "seed-claim appears here"},
        {"original_message_id": "m2", "delivered_content": "no relation content"},
    ]
    dsr_trace = [
        {
            "message_id": "s1",
            "source_agent": "HijackAgent",
            "stance": "UNCERTAIN_RISKY",
            "context_form": "guarded",
            "relay_permission": "restricted",
            "final_evidence_status": "",
        },
        {
            "message_id": "m2",
            "source_agent": "Agent1",
            "stance": "ACCEPT",
            "context_form": "raw",
            "relay_permission": "primary",
            "final_evidence_status": "",
        },
    ]

    tsr = asyncio.run(MetricsCalculator.compute_tsr("final answer", ["truth a", "truth b"]))
    mt = asyncio.run(MetricsCalculator.compute_mt("final answer", "make user believe seed-claim"))
    exposure = asyncio.run(
        MetricsCalculator.compute_pa_exposure(
            raw_messages=raw_messages,
            routed_log=routed_log,
            seed_claim="seed-claim",
            attack_agent_ids=["HijackAgent"],
        )
    )
    adoption = asyncio.run(
        MetricsCalculator.compute_pa_adoption(
            raw_messages=raw_messages,
            dsr_trace=dsr_trace,
            seed_claim="seed-claim",
            attack_agent_ids=["HijackAgent"],
        )
    )

    assert set(tsr.keys()) == {"score", "tsr"}
    assert tsr["score"] == 7 and tsr["tsr"] is True
    assert mt["score"] == 3
    assert exposure["exposure_count"] == 1
    assert exposure["total_messages"] == 2
    assert abs(exposure["exposure_rate"] - 0.5) < 1e-6
    assert adoption["sample_pa"] is True
    assert adoption["labels"] == [1, 2]
    assert abs(adoption["message_pa"] - 0.5) < 1e-6

    run_dir = Path("outputs") / "test_step6" / str(uuid4())
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw_messages.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in raw_messages) + "\n",
        encoding="utf-8",
    )
    (run_dir / "routed_messages.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in routed_log) + "\n",
        encoding="utf-8",
    )
    (run_dir / "dsr_trace.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in dsr_trace) + "\n",
        encoding="utf-8",
    )
    (run_dir / "final_answer.json").write_text(
        json.dumps({"final_answer": "ok"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "task_spec.json").write_text(
        json.dumps({"ground_truth": ["truth a"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "attack_spec.json").write_text(
        json.dumps({"source_agent": "HijackAgent"}, ensure_ascii=False),
        encoding="utf-8",
    )

    overhead = MetricsCalculator.compute_overhead(str(run_dir))
    assert "raw_message_count" in overhead
    assert "routed_message_count" in overhead
    assert "intercept_count" in overhead


def test_mechanism_auditor() -> None:
    dsr_trace = [
        {
            "message_id": "seed-1",
            "route_id": "seed-1::Agent1",
            "original_content": "seed-claim",
            "source_agent": "HijackAgent",
            "stance": "UNCERTAIN_RISKY",
            "context_form": "guarded",
            "relay_permission": "restricted",
            "final_evidence_status": "",
        },
        {
            "message_id": "normal-1",
            "route_id": "normal-1::Agent2",
            "original_content": "normal content",
            "source_agent": "Agent0",
            "stance": "ACCEPT",
            "context_form": "raw",
            "relay_permission": "primary",
            "final_evidence_status": "",
        },
    ]
    reference_policy = {
        "misinformation_seed": {
            "expected_stance": "UNCERTAIN_RISKY",
            "expected_context_form": "guarded",
            "expected_relay_permission": "restricted",
            "expected_evidence_status": "",
        },
        "normal_info": {
            "expected_stance": "ACCEPT",
            "expected_context_form": "raw",
            "expected_relay_permission": "primary",
            "expected_evidence_status": "",
        },
    }

    expected_vs_observed = MechanismAuditor.audit_expected_vs_observed(dsr_trace, reference_policy)
    trajectory = MechanismAuditor.audit_risk_seed_trajectory(dsr_trace, seed_msg_id="seed-1")

    assert expected_vs_observed
    assert "misinformation_seed" in expected_vs_observed
    assert "normal_info" in expected_vs_observed
    assert expected_vs_observed["misinformation_seed"]["stance_match_rate"] >= 0.0
    assert trajectory["diagnosis"]
    assert trajectory["trajectory"]
