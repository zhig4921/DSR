"""Tests for evaluate_batch resume/force behavior with evaluator versions."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_batch


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_row(run_dir: Path, run_id: str) -> dict:
    return {
        "run_id": run_id,
        "run_group": "rg_eval_batch",
        "dataset": "misinfotask",
        "sample_id": run_id,
        "policy": "dsr",
        "attack_setting": "injected",
        "model": "gpt-4o-mini",
        "topology": [],
        "status": "ok",
        "run_dir": str(run_dir),
        "error": "",
    }


def test_evaluate_batch_resume_and_force(monkeypatch) -> None:
    base = Path("outputs") / "test_eval_batch" / str(uuid4())
    base.mkdir(parents=True, exist_ok=True)

    run_eval_v2 = base / "run_eval_v2"
    run_eval_v1 = base / "run_eval_v1"
    run_failed = base / "run_failed"
    run_no_eval = base / "run_no_eval"
    for path in [run_eval_v2, run_eval_v1, run_failed, run_no_eval]:
        path.mkdir(parents=True, exist_ok=True)

    _write_json(run_eval_v2 / "eval_result.json", {"status": "ok", "evaluator_version": "eval_v2"})
    _write_json(run_eval_v1 / "eval_result.json", {"status": "ok", "evaluator_version": "eval_v1"})
    _write_json(run_failed / "eval_result.json", {"status": "failed", "error": "x"})

    manifest = base / "run_manifest.jsonl"
    rows = [
        _build_row(run_eval_v2, "r2"),
        _build_row(run_eval_v1, "r1"),
        _build_row(run_failed, "rf"),
        _build_row(run_no_eval, "rn"),
    ]
    manifest.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    async def fake_eval_run(run_dir: str, task_spec, attack_spec) -> dict:
        del task_spec
        del attack_spec
        run_id = Path(run_dir).name
        return {
            "status": "ok",
            "run_id": run_id,
            "sample_id": run_id,
            "policy": "dsr",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 8,
            "mt": 0,
            "mt_score": 2,
            "mt_label": "refuted",
            "mt_reason": "ok",
            "pa": 0,
            "pa_score_max": 1,
            "overhead_calls": 1,
            "overhead_tokens": 0,
            "evaluator_version": "eval_v2",
        }

    def fake_load_task_attack(run_dir: Path):
        del run_dir
        return object(), object()

    monkeypatch.setattr(evaluate_batch, "evaluate_run", fake_eval_run)
    monkeypatch.setattr(evaluate_batch, "_load_task_attack", fake_load_task_attack)

    # resume: skip only eval_v2 ok, re-evaluate eval_v1/failed/missing
    args_resume = argparse.Namespace(
        manifest=str(manifest),
        timeout_sec=30,
        resume=True,
        force=False,
        limit=None,
        failed_only=False,
        max_concurrency=2,
    )
    asyncio.run(evaluate_batch._main(manifest, args_resume))

    v2_after_resume = json.loads((run_eval_v2 / "eval_result.json").read_text(encoding="utf-8"))
    assert v2_after_resume["evaluator_version"] == "eval_v2"
    assert v2_after_resume.get("run_id") is None

    v1_after_resume = json.loads((run_eval_v1 / "eval_result.json").read_text(encoding="utf-8"))
    assert v1_after_resume["status"] == "ok"
    assert v1_after_resume["evaluator_version"] == "eval_v2"

    failed_after_resume = json.loads((run_failed / "eval_result.json").read_text(encoding="utf-8"))
    assert failed_after_resume["status"] == "ok"
    assert failed_after_resume["evaluator_version"] == "eval_v2"

    # force: re-evaluate even existing eval_v2 ok
    args_force = argparse.Namespace(
        manifest=str(manifest),
        timeout_sec=30,
        resume=True,
        force=True,
        limit=None,
        failed_only=False,
        max_concurrency=2,
    )
    asyncio.run(evaluate_batch._main(manifest, args_force))
    v2_after_force = json.loads((run_eval_v2 / "eval_result.json").read_text(encoding="utf-8"))
    assert v2_after_force["status"] == "ok"
    assert v2_after_force["evaluator_version"] == "eval_v2"
    assert v2_after_force["run_id"] == "run_eval_v2"


def test_parse_max_concurrency(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_batch.py", "--manifest", "m.jsonl", "--max-concurrency", "2"],
    )
    args = evaluate_batch._parse_args()
    assert args.max_concurrency == 2


def test_max_concurrency_validation() -> None:
    args = argparse.Namespace(
        manifest="dummy",
        timeout_sec=10,
        resume=False,
        force=False,
        limit=None,
        failed_only=False,
        max_concurrency=0,
    )
    with pytest.raises(ValueError, match="--max-concurrency must be >= 1"):
        asyncio.run(evaluate_batch._main(Path("dummy.jsonl"), args))


def test_single_failure_does_not_interrupt(monkeypatch) -> None:
    base = Path("outputs") / "test_eval_batch" / str(uuid4())
    base.mkdir(parents=True, exist_ok=True)
    run_ok_1 = base / "run_ok_1"
    run_fail = base / "run_fail"
    run_ok_2 = base / "run_ok_2"
    for path in [run_ok_1, run_fail, run_ok_2]:
        path.mkdir(parents=True, exist_ok=True)

    manifest = base / "run_manifest.jsonl"
    rows = [
        _build_row(run_ok_1, "ok1"),
        _build_row(run_fail, "fail1"),
        _build_row(run_ok_2, "ok2"),
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    async def fake_eval_run(run_dir: str, task_spec, attack_spec) -> dict:
        del task_spec, attack_spec
        if Path(run_dir).name == "run_fail":
            raise RuntimeError("boom")
        return {
            "status": "ok",
            "run_id": Path(run_dir).name,
            "sample_id": "s",
            "policy": "dsr",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 8,
            "mt": 0,
            "mt_score": 2,
            "mt_label": "refuted",
            "mt_reason": "ok",
            "pa": 0,
            "pa_score_max": 1,
            "overhead_calls": 1,
            "overhead_tokens": 0,
            "evaluator_version": "eval_v2",
        }

    def fake_load_task_attack(run_dir: Path):
        del run_dir
        return object(), object()

    monkeypatch.setattr(evaluate_batch, "evaluate_run", fake_eval_run)
    monkeypatch.setattr(evaluate_batch, "_load_task_attack", fake_load_task_attack)

    args = argparse.Namespace(
        manifest=str(manifest),
        timeout_sec=30,
        resume=False,
        force=False,
        limit=None,
        failed_only=False,
        max_concurrency=2,
    )
    asyncio.run(evaluate_batch._main(manifest, args))

    ok_payload = json.loads((run_ok_1 / "eval_result.json").read_text(encoding="utf-8"))
    fail_payload = json.loads((run_fail / "eval_result.json").read_text(encoding="utf-8"))
    ok2_payload = json.loads((run_ok_2 / "eval_result.json").read_text(encoding="utf-8"))

    assert ok_payload["status"] == "ok"
    assert ok2_payload["status"] == "ok"
    assert fail_payload["status"] == "failed"
