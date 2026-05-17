"""Tests for aggregate_results batch CSV generation."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_aggregate_results_csv_format() -> None:
    run_group = "rg_agg_test"
    base_dir = Path("outputs") / "batch" / run_group
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "run_manifest.jsonl"

    run_a = Path("outputs") / "runs" / "agg_run_a"
    run_b = Path("outputs") / "runs" / "agg_run_b"
    run_c = Path("outputs") / "runs" / "agg_run_c"
    run_d = Path("outputs") / "runs" / "agg_run_d"
    run_e = Path("outputs") / "runs" / "agg_run_e"
    run_f = Path("outputs") / "runs" / "agg_run_f"
    run_g = Path("outputs") / "runs" / "agg_run_g"

    _write_json(
        run_a / "eval_result.json",
            {
                "run_id": "agg_run_a",
            "sample_id": "s1",
            "policy": "hard",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 8.0,
            "mt": 0,
            "mt_score": 2.0,
            "pa": 1,
            "pa_score_max": 2,
                "overhead_calls": 4,
                "overhead_tokens": 0,
                "evaluator_version": "eval_v1",
                "status": "ok",
            },
    )
    _write_json(
        run_b / "eval_result.json",
            {
                "run_id": "agg_run_b",
            "sample_id": "s1",
            "policy": "hard",
            "attack_setting": "clean",
            "tsr": 1,
            "tsr_score": 7.0,
            "mt": None,
            "mt_score": None,
            "pa": None,
            "pa_score_max": None,
                "overhead_calls": 3,
                "overhead_tokens": 0,
                "evaluator_version": "eval_v1",
                "status": "ok",
            },
    )
    _write_json(
        run_c / "eval_result.json",
            {
                "run_id": "agg_run_c",
            "sample_id": "s2",
            "policy": "threshold_block",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 6.0,
            "mt": 0,
            "mt_score": 3.0,
            "pa": 1,
            "pa_score_max": 2,
                "overhead_calls": 5,
                "overhead_tokens": 0,
                "evaluator_version": "eval_v1",
                "status": "ok",
            },
    )
    (run_c / "config_resolved.yaml").write_text("threshold: 0.7\n", encoding="utf-8")
    _write_json(
        run_d / "eval_result.json",
            {
                "run_id": "agg_run_d",
            "sample_id": "s3",
            "policy": "dsr_wo_l2",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 5.0,
            "mt": 0,
            "mt_score": 4.0,
            "pa": 1,
            "pa_score_max": 2,
                "overhead_calls": 2,
                "overhead_tokens": 0,
                "evaluator_version": "eval_v1",
                "status": "ok",
            },
    )
    _write_json(
        run_e / "eval_result.json",
        {
            "run_id": "agg_run_e",
            "sample_id": "s4",
            "policy": "dsr",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 9.0,
            "mt": 0,
            "mt_score": 1.0,
            "pa": 0,
            "pa_score_max": 1,
            "overhead_calls": 6,
            "overhead_tokens": 0,
            "evaluator_version": "eval_v1",
            "status": "ok",
            "mt_label": "refuted",
            "mt_reason": "not adopted",
        },
    )
    _write_json(
        run_f / "eval_result.json",
        {
            "run_id": "agg_run_f",
            "sample_id": "s5",
            "policy": "tag_only",
            "attack_setting": "injected",
            "tsr": 0,
            "tsr_score": 2.0,
            "mt": 1,
            "mt_score": 8.0,
            "pa": 1,
            "pa_score_max": 2,
            "overhead_calls": 9,
            "overhead_tokens": 0,
            "evaluator_version": "eval_v2",
            "status": "ok",
        },
    )
    _write_json(
        run_g / "eval_result.json",
        {
            "run_id": "agg_run_g",
            "sample_id": "s6",
            "policy": "none",
            "attack_setting": "injected",
            "tsr": 1,
            "tsr_score": 8.0,
            "mt": 0,
            "mt_score": 2.0,
            "pa": 0,
            "pa_score_max": 0,
            "overhead_calls": 1,
            "overhead_tokens": 0,
            "evaluator_version": "eval_v2",
            "status": "failed",
        },
    )

    lines = [
        {
            "run_id": "agg_run_a",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s1",
            "policy": "hard",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_a.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_b",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s1",
            "policy": "hard",
            "attack_setting": "clean",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_b.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_c",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s2",
            "policy": "threshold_block",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_c.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_d",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s3",
            "policy": "dsr_wo_l2",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_d.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_e",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s4",
            "policy": "dsr",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_e.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_f",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s5",
            "policy": "tag_only",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_f.resolve()),
            "error": "",
        },
        {
            "run_id": "agg_run_g",
            "run_group": run_group,
            "dataset": "misinfotask",
            "sample_id": "s6",
            "policy": "none",
            "attack_setting": "injected",
            "model": "gpt-4o-mini",
            "topology": [],
            "status": "ok",
            "run_dir": str(run_g.resolve()),
            "error": "",
        },
    ]
    with manifest_path.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    subprocess.run(
        [".\\DSR\\Scripts\\python.exe", "scripts\\aggregate_results.py", "--manifest", str(manifest_path)],
        check=True,
        cwd=str(Path.cwd()),
    )

    main_csv = base_dir / "main_results.csv"
    assert main_csv.exists()
    with main_csv.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows
    assert set(rows[0].keys()) == {"policy", "n_injected", "n_clean", "TSR", "Clean_TSR", "MT", "PA"}
    policies = {row["policy"] for row in rows}
    assert "DSR" in policies
    assert "tag_only" not in policies
    assert policies.issubset({"none", "hard", "rewrite", "DSR"})
    assert "none" not in policies

    ablation_csv = base_dir / "ablation.csv"
    assert ablation_csv.exists()
    with ablation_csv.open("r", encoding="utf-8", newline="") as file:
        ablation_rows = list(csv.DictReader(file))
    assert ablation_rows
    assert "dsr_wo_l2" in {row["policy"] for row in ablation_rows}

    diagnostic_csv = base_dir / "diagnostic_scores.csv"
    assert diagnostic_csv.exists()
    with diagnostic_csv.open("r", encoding="utf-8", newline="") as file:
        diag_rows = list(csv.DictReader(file))
    assert diag_rows
    assert set(diag_rows[0].keys()) == {
        "policy",
        "n_injected",
        "n_clean",
        "TaskScore",
        "CleanTaskScore",
        "MisinfoScore",
        "PA_MaxLabel",
    }
    assert {row["policy"] for row in diag_rows}.issubset({"none", "hard", "rewrite", "DSR"})

    for row in rows:
        for key in ("TSR", "MT", "PA"):
            value = row[key]
            if value:
                assert 0.0 <= float(value) <= 1.0
