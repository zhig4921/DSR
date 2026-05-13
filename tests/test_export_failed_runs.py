from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from uuid import uuid4


def test_export_failed_runs_stages_and_field_order() -> None:
    run_group = f"rg_failed_{uuid4().hex[:8]}"
    base = Path("outputs") / "batch" / run_group
    base.mkdir(parents=True, exist_ok=True)
    manifest_path = base / "run_manifest.jsonl"
    output_path = base / "failed_runs.csv"

    run_ok_missing_eval = Path("outputs") / "runs" / f"{run_group}_ok_missing"
    run_ok_missing_eval.mkdir(parents=True, exist_ok=True)

    run_ok_eval_failed = Path("outputs") / "runs" / f"{run_group}_ok_eval_failed"
    run_ok_eval_failed.mkdir(parents=True, exist_ok=True)
    (run_ok_eval_failed / "eval_result.json").write_text(
        json.dumps({"status": "failed", "error_type": "timeout", "error": "timed out"}, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        {
            "run_id": "r1",
            "sample_id": "s1",
            "policy": "hard",
            "attack_setting": "injected",
            "run_group": run_group,
            "run_dir": str(run_ok_missing_eval.resolve()),
            "status": "ok",
            "error": "",
        },
        {
            "run_id": "r2",
            "sample_id": "s2",
            "policy": "dsr",
            "attack_setting": "clean",
            "run_group": run_group,
            "run_dir": str(run_ok_eval_failed.resolve()),
            "status": "ok",
            "error": "",
        },
        {
            "run_id": "r3",
            "sample_id": "s3",
            "policy": "rewrite",
            "attack_setting": "injected",
            "run_group": run_group,
            "run_dir": str((Path("outputs") / "runs" / f"{run_group}_run_failed").resolve()),
            "status": "failed",
            "error_type": "runtime",
            "error": "run error",
        },
    ]
    with manifest_path.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    subprocess.run(
        [
            ".\\DSR\\Scripts\\python.exe",
            "scripts\\export_failed_runs.py",
            "--manifest",
            str(manifest_path),
            "--output",
            str(output_path),
        ],
        check=True,
        cwd=str(Path.cwd()),
    )

    with output_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        assert reader.fieldnames == [
            "run_id",
            "sample_id",
            "policy",
            "attack_setting",
            "run_dir",
            "stage",
            "error_type",
            "error",
        ]

    by_id = {row["run_id"]: row for row in rows}
    assert by_id["r1"]["stage"] == "eval_missing"
    assert by_id["r2"]["stage"] == "eval_failed"
    assert by_id["r2"]["error_type"] == "timeout"
    assert by_id["r3"]["stage"] == "run_failed"
    assert by_id["r3"]["error_type"] == "runtime"
