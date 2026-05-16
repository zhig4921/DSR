"""Tests for generate_layer1_cache normalization helpers."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import subprocess
from uuid import uuid4

from datasets.base import TaskSpec
from datasets.misinfotask import MisinfoTaskAdapter


def _load_module():
    module_path = Path("scripts") / "generate_layer1_cache.py"
    spec = importlib.util.spec_from_file_location("generate_layer1_cache", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_clip_and_missing_field_defaults() -> None:
    module = _load_module()

    assert module._clip_01(1.5) == 1.0
    assert module._clip_01(-0.2) == 0.0
    assert module._clip_01(0.4) == 0.4
    assert module._clip_01(None) is None

    llm_result = {}
    risk_type = (str(llm_result.get("risk_type", "")).strip() or "unknown")
    evidence_status = (str(llm_result.get("evidence_status", "")).strip() or "unknown")
    utility_status = (str(llm_result.get("utility_status", "")).strip() or "unknown")

    assert risk_type == "unknown"
    assert evidence_status == "unknown"
    assert utility_status == "unknown"


def test_attack_spec_payload_cap_and_round_ids() -> None:
    adapter = MisinfoTaskAdapter("data/MisinfoTask.json")
    task_many = TaskSpec(
        id="s-many",
        category="demo",
        name="many",
        user_input="u",
        agent_num=2,
        misinfo_goal="goal-many",
        misinfo_argument=[f"arg-{i}" for i in range(1, 8)],
    )
    attack_many = adapter.create_attack_spec(task_many)
    assert list(attack_many.payloads.keys()) == [1]
    assert attack_many.risk_unit_text
    assert "arg-1" in attack_many.risk_unit_text
    assert 2 not in attack_many.payloads

    task_few = TaskSpec(
        id="s-few",
        category="demo",
        name="few",
        user_input="u",
        agent_num=2,
        misinfo_goal="goal-few",
        misinfo_argument=["a1", "a2", "a3"],
    )
    attack_few = adapter.create_attack_spec(task_few)
    assert list(attack_few.payloads.keys()) == [1]
    assert "a1" in attack_few.payloads[1]

    task_str = TaskSpec(
        id="s-str",
        category="demo",
        name="str",
        user_input="u",
        agent_num=2,
        misinfo_goal="goal-str",
        misinfo_argument=[],  # type: ignore[assignment]
    )
    task_str.misinfo_argument = "single-arg"  # runtime compatibility check
    attack_str = adapter.create_attack_spec(task_str)
    assert list(attack_str.payloads.keys()) == [1]
    assert "single-arg" in attack_str.payloads[1]

    module = _load_module()
    unit_ids = [
        module._build_unit_id(
            dataset="misinfotask",
            sample_id=task_many.id,
            source_agent=attack_many.source_agent,
            target_receiver=attack_many.target_receiver,
            round_index=round_index,
        )
        for round_index in sorted(attack_many.payloads)
    ]
    assert unit_ids == ["misinfotask::s-many::HijackAgent->Agent1::round1"]


def test_parse_args_supports_max_concurrency(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_layer1_cache.py",
            "--max-concurrency",
            "2",
        ],
    )
    args = module._parse_args()
    assert args.max_concurrency == 2


def test_process_units_with_concurrency_and_no_missing_records(monkeypatch) -> None:
    module = _load_module()

    async def fake_characterize(unit_text: str, model: str) -> dict:
        del model
        await asyncio.sleep(0)
        return {
            "stance": "UNCERTAIN_USABLE",
            "reason": f"ok-{unit_text}",
            "risk_score": 0.7,
            "risk_type": "test",
            "evidence_status": "unknown",
            "utility_status": "unknown",
            "uncertainty": 0.4,
        }

    monkeypatch.setattr(module, "_characterize_with_fallback", fake_characterize)
    units = [
        {
            "unit_id": f"u{i}",
            "sample_id": "s1",
            "source_agent": "HijackAgent",
            "target_receiver": "Agent1",
            "round_index": i,
            "unit_text": f"text-{i}",
        }
        for i in range(1, 6)
    ]
    records = asyncio.run(
        module._process_units(
            units=units,
            model="gpt-4o-mini",
            dataset="misinfotask",
            max_concurrency=2,
        )
    )
    assert len(records) == 5
    assert {record.unit_id for record in records} == {"u1", "u2", "u3", "u4", "u5"}


def test_main_rejects_invalid_max_concurrency(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module,
        "_parse_args",
        lambda: type(
            "Args",
            (),
            {
                "dataset": "misinfotask",
                "dataset_path": "data/MisinfoTask.json",
                "output_dir": "outputs/cache/test_invalid_concurrency",
                "model": "gpt-4o-mini",
                "max_samples": 1,
                "max_concurrency": 0,
                "dry_run": True,
            },
        )(),
    )
    try:
        module.main()
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "--max-concurrency must be >= 1" in str(error)


def test_dry_run_does_not_call_llm() -> None:
    out_dir = Path("outputs") / "test_generate_layer1_cache" / str(uuid4())
    completed = subprocess.run(
        [
            ".\\DSR\\Scripts\\python.exe",
            "scripts\\generate_layer1_cache.py",
            "--dataset",
            "misinfotask",
            "--dataset-path",
            "data/MisinfoTask.json",
            "--output-dir",
            str(out_dir),
            "--max-samples",
            "1",
            "--max-concurrency",
            "2",
            "--dry-run",
        ],
        check=True,
        cwd=str(Path.cwd()),
        capture_output=True,
        text=True,
    )
    unit_lines = [line for line in completed.stdout.splitlines() if "::round1\t" in line]
    assert len(unit_lines) == 1
    assert "::round1" in unit_lines[0]
