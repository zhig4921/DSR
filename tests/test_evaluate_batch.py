"""Tests for evaluate_batch resume/force behavior with evaluator versions."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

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
    )
    asyncio.run(evaluate_batch._main(manifest, args_force))
    v2_after_force = json.loads((run_eval_v2 / "eval_result.json").read_text(encoding="utf-8"))
    assert v2_after_force["status"] == "ok"
    assert v2_after_force["evaluator_version"] == "eval_v2"
    assert v2_after_force["run_id"] == "run_eval_v2"
