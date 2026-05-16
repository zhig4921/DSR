from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from experiment_records import validate_layer1_cache


def _write_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"unit_id":"u1","stance":"ACCEPT"}\n', encoding="utf-8")


def test_validate_layer1_cache_rejects_prompt_version_mismatch_v1_vs_v2() -> None:
    root = Path("outputs") / "test_validate_cache_strict" / str(uuid4())
    cache_path = root / "layer1_cache.jsonl"
    _write_jsonl(cache_path)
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

    try:
        validate_layer1_cache(
            str(cache_path),
            expected_model="gpt-4o-mini",
            expected_prompt_version="layer1_v1",
        )
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "prompt_version mismatch" in str(error)


def test_validate_layer1_cache_accepts_exact_prompt_version_match() -> None:
    root = Path("outputs") / "test_validate_cache_strict" / str(uuid4())
    cache_path = root / "layer1_cache.jsonl"
    _write_jsonl(cache_path)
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
