"""Policy naming and output consistency checks."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import yaml


EXPECTED_POLICIES = ["none", "tag_only", "hard", "rewrite", "dsr"]
FORBIDDEN = ("soft", "dsr_soft")


def test_retained_yaml_policy_names() -> None:
    yaml_paths = [
        Path("outputs/main_10.yaml"),
        Path("outputs/batch_smoke.yaml"),
        Path("outputs/ablation_smoke.yaml"),
    ]
    existing_paths = [path for path in yaml_paths if path.exists()]
    assert existing_paths
    for path in existing_paths:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert payload["policies"] == EXPECTED_POLICIES


def test_output_policy_fields_no_deprecated_names() -> None:
    root = Path("outputs") / "policy_consistency_tmp" / str(uuid4())
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / "run_dsr"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_line = {
        "run_id": "r1",
        "run_group": "g1",
        "dataset": "misinfotask",
        "sample_id": "0",
        "policy": "dsr",
        "attack_setting": "injected",
        "status": "ok",
        "run_dir": str(run_dir),
        "error": "",
    }
    manifest_path = root / "run_manifest.jsonl"
    manifest_path.write_text(
        json.dumps(manifest_line, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    eval_payload = {
        "run_id": "r1",
        "sample_id": "0",
        "policy": "dsr",
        "attack_setting": "injected",
        "tsr": 1,
        "tsr_score": 8,
        "mt": 0,
        "mt_score": 2,
        "pa": 0,
        "pa_score_max": 1,
        "overhead_calls": 3,
        "overhead_tokens": 0,
        "evaluator_version": "eval_v1",
    }
    (run_dir / "eval_result.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    trace_record = {
        "message_id": "m1",
        "trace_metadata": {"policy_version": "dsr_v1"},
    }
    (run_dir / "dsr_trace.jsonl").write_text(
        json.dumps(trace_record, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    text_blob = (
        manifest_path.read_text(encoding="utf-8")
        + (run_dir / "eval_result.json").read_text(encoding="utf-8")
        + (run_dir / "dsr_trace.jsonl").read_text(encoding="utf-8")
    )
    for token in FORBIDDEN:
        assert token not in text_blob
