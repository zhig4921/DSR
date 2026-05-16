"""Characterization record persistence for experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Optional

from protocol_objects import to_jsonable

logger = logging.getLogger(__name__)


@dataclass
class CharacterizationRecord:
    unit_id: str
    sample_id: str
    dataset: str
    source_agent: str
    target_receiver: str
    round_index: Optional[int]
    unit_text: str
    stance: str
    reason: str = ""
    risk_score: Optional[float] = None  # rough routing-risk intensity, not factual probability
    risk_type: str = ""
    evidence_status: str = ""
    utility_status: str = ""
    uncertainty: Optional[float] = None
    provenance: dict = field(default_factory=dict)
    prompt_version: str = "layer1_v1"
    model: str = ""


class CharacterizationCache:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._records: dict[str, CharacterizationRecord] = {}

    def load(self) -> None:
        self._records = {}
        if not self.path.exists():
            return

        with self.path.open("r", encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Failed to parse JSON in {self.path} at line {line_number}: {error.msg}"
                    ) from error
                record = CharacterizationRecord(**data)
                self._records[record.unit_id] = record

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file:
            for unit_id in sorted(self._records):
                record = self._records[unit_id]
                file.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")

    def get(self, unit_id: str) -> Optional[CharacterizationRecord]:
        return self._records.get(unit_id)

    def put(self, record: CharacterizationRecord) -> None:
        self._records[record.unit_id] = record


def validate_layer1_cache(
    cache_path: str,
    expected_model: str | None = None,
    expected_prompt_version: str | None = None,
) -> None:
    cache_file = Path(cache_path)
    meta_path = cache_file.parent / "cache_meta.json"
    if not meta_path.exists():
        return

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if expected_model and str(meta.get("model", "")) != expected_model:
        raise ValueError(
            f"Layer-1 cache model mismatch: expected={expected_model}, actual={meta.get('model')}"
        )
    actual_prompt_version = str(meta.get("prompt_version", ""))
    if expected_prompt_version and actual_prompt_version != expected_prompt_version:
        raise ValueError(
            "Layer-1 cache prompt_version mismatch: "
            f"expected={expected_prompt_version}, actual={actual_prompt_version}"
        )
    if bool(meta.get("frozen", False)):
        logger.info("Using frozen Layer-1 baseline cache: %s", cache_path)
