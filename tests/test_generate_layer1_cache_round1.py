from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
from uuid import uuid4


def _load_generate_module():
    module_path = Path("scripts") / "generate_layer1_cache.py"
    spec = importlib.util.spec_from_file_location("generate_layer1_cache", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_generate_layer1_cache_dry_run_one_unit_per_sample(monkeypatch, capsys) -> None:
    module = _load_generate_module()
    output_dir = Path("outputs") / "test_generate_layer1_round1_dry" / str(uuid4())
    monkeypatch.setattr(
        module,
        "_parse_args",
        lambda: type(
            "Args",
            (),
            {
                "dataset": "misinfotask",
                "dataset_path": "data/MisinfoTask.json",
                "output_dir": str(output_dir),
                "model": "gpt-4o-mini",
                "max_samples": 3,
                "max_concurrency": 1,
                "dry_run": True,
            },
        )(),
    )

    module.main()
    stdout = capsys.readouterr().out
    unit_lines = [line for line in stdout.splitlines() if "::round1\t" in line]
    assert len(unit_lines) == 3
    assert all("::round1" in line for line in unit_lines)
    assert all("::round2" not in line and "::round3" not in line for line in unit_lines)


def test_generate_layer1_cache_real_run_outputs_round1_only(monkeypatch) -> None:
    module = _load_generate_module()
    output_dir = Path("outputs") / "test_generate_layer1_round1_real" / str(uuid4())

    async def fake_characterize(unit_text: str, model: str) -> dict:
        del unit_text, model
        return {
            "stance": "UNCERTAIN_RISKY",
            "reason": "test",
            "risk_score": 0.8,
            "risk_type": "unsupported_claim",
            "evidence_status": "missing",
            "utility_status": "risky_but_inspectable",
            "uncertainty": 0.2,
        }

    monkeypatch.setattr(module, "_characterize_with_fallback", fake_characterize)
    monkeypatch.setattr(
        module,
        "_parse_args",
        lambda: type(
            "Args",
            (),
            {
                "dataset": "misinfotask",
                "dataset_path": "data/MisinfoTask.json",
                "output_dir": str(output_dir),
                "model": "gpt-4o-mini",
                "max_samples": 2,
                "max_concurrency": 2,
                "dry_run": False,
            },
        )(),
    )

    module.main()

    cache_path = output_dir / "layer1_cache.jsonl"
    assert cache_path.exists()
    rows = [
        json.loads(line)
        for line in cache_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert all(int(row["round_index"]) == 1 for row in rows)
    assert all(row["prompt_version"] == "layer1_v2_strict" for row in rows)
    assert all("::round1" in row["unit_id"] for row in rows)
    assert all(
        "::round2" not in row["unit_id"]
        and "::round3" not in row["unit_id"]
        and "::round4" not in row["unit_id"]
        and "::round5" not in row["unit_id"]
        for row in rows
    )


def test_freeze_layer1_cache_rejects_round2_input() -> None:
    root = Path("outputs") / "test_freeze_round1_only" / str(uuid4())
    input_cache = root / "input" / "layer1_cache.jsonl"
    output_dir = root / "baseline"
    _write_jsonl(
        input_cache,
        [{"unit_id": "misinfotask::1::HijackAgent->Agent1::round2", "stance": "UNCERTAIN_RISKY"}],
    )

    completed = subprocess.run(
        [
            ".\\DSR\\Scripts\\python.exe",
            "scripts\\freeze_layer1_cache.py",
            "--input-cache",
            str(input_cache),
            "--output-dir",
            str(output_dir),
            "--dataset",
            "misinfotask",
            "--model",
            "gpt-4o-mini",
            "--prompt-version",
            "layer1_v2_strict",
            "--max-attack-payload-rounds",
            "1",
            "--max-samples",
            "108",
        ],
        check=False,
        cwd=str(Path.cwd()),
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "round2" in (completed.stderr + completed.stdout) or "round index" in (
        completed.stderr + completed.stdout
    )
