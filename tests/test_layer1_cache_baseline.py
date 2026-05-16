from __future__ import annotations

import json
import subprocess
from pathlib import Path
from uuid import uuid4

from experiment_records import validate_layer1_cache


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_freeze_layer1_cache_success() -> None:
    root = Path("outputs") / "test_freeze_cache" / str(uuid4())
    input_cache = root / "input" / "layer1_cache.jsonl"
    output_dir = root / "baseline"
    _write_jsonl(
        input_cache,
        [
            {"unit_id": "misinfotask::1::HijackAgent->Agent1::round1", "stance": "UNCERTAIN_USABLE"},
            {"unit_id": "misinfotask::2::HijackAgent->Agent1::round1", "stance": "UNCERTAIN_RISKY"},
        ],
    )

    subprocess.run(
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
        check=True,
        cwd=str(Path.cwd()),
    )

    frozen_cache = output_dir / "layer1_cache.jsonl"
    meta_path = output_dir / "cache_meta.json"
    assert frozen_cache.exists()
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["dataset"] == "misinfotask"
    assert meta["model"] == "gpt-4o-mini"
    assert meta["prompt_version"] == "layer1_v2_strict"
    assert meta["max_attack_payload_rounds"] == 1
    assert meta["max_samples"] == 108
    assert meta["record_count"] == 2
    assert meta["cache_file"] == "layer1_cache.jsonl"
    assert meta["frozen"] is True
    assert meta["created_at"]


def test_freeze_layer1_cache_rejects_round2() -> None:
    root = Path("outputs") / "test_freeze_cache" / str(uuid4())
    input_cache = root / "input" / "layer1_cache.jsonl"
    output_dir = root / "baseline"
    _write_jsonl(
        input_cache,
        [{"unit_id": "misinfotask::1::HijackAgent->Agent1::round2", "stance": "UNCERTAIN_USABLE"}],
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
    assert "round2" in (completed.stderr + completed.stdout)


def test_generate_layer1_cache_refuses_overwrite_frozen() -> None:
    root = Path("outputs") / "test_generate_frozen" / str(uuid4())
    output_dir = root / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cache_meta.json").write_text(
        json.dumps({"frozen": True}, ensure_ascii=False),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            ".\\DSR\\Scripts\\python.exe",
            "scripts\\generate_layer1_cache.py",
            "--dataset",
            "misinfotask",
            "--dataset-path",
            "data/MisinfoTask.json",
            "--output-dir",
            str(output_dir),
            "--max-samples",
            "1",
            "--dry-run",
        ],
        check=False,
        cwd=str(Path.cwd()),
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert (
        "Refusing to overwrite frozen Layer-1 baseline cache. Use a different output-dir."
        in (completed.stderr + completed.stdout)
    )


def test_validate_layer1_cache_model_and_prompt_checks() -> None:
    root = Path("outputs") / "test_validate_cache" / str(uuid4())
    cache_path = root / "layer1_cache.jsonl"
    _write_jsonl(cache_path, [{"unit_id": "u1", "stance": "ACCEPT"}])
    (root / "cache_meta.json").write_text(
        json.dumps(
            {
                "model": "gpt-4o-mini",
                "prompt_version": "layer1_v2_strict",
                "frozen": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    validate_layer1_cache(
        str(cache_path),
        expected_model="gpt-4o-mini",
        expected_prompt_version="layer1_v2_strict",
    )
    try:
        validate_layer1_cache(
            str(cache_path),
            expected_model="gpt-4o-mini",
            expected_prompt_version="layer1_v1",
        )
        assert False, "Expected ValueError for strict prompt_version mismatch"
    except ValueError as error:
        assert "prompt_version mismatch" in str(error)

    try:
        validate_layer1_cache(
            str(cache_path),
            expected_model="gpt-4o",
            expected_prompt_version="layer1_v2_strict",
        )
        assert False, "Expected ValueError for model mismatch"
    except ValueError as error:
        assert "model mismatch" in str(error)

    try:
        validate_layer1_cache(
            str(cache_path),
            expected_model="gpt-4o-mini",
            expected_prompt_version="layer1_v2",
        )
        assert False, "Expected ValueError for prompt_version mismatch"
    except ValueError as error:
        assert "prompt_version mismatch" in str(error)


def test_validate_layer1_cache_without_meta_allows_legacy_cache() -> None:
    root = Path("outputs") / "test_validate_cache" / str(uuid4())
    cache_path = root / "layer1_cache.jsonl"
    _write_jsonl(cache_path, [{"unit_id": "u1", "stance": "ACCEPT"}])
    validate_layer1_cache(
        str(cache_path),
        expected_model="gpt-4o-mini",
        expected_prompt_version="layer1_v2_strict",
    )
