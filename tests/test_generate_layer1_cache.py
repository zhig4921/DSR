"""Tests for generate_layer1_cache normalization helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path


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
