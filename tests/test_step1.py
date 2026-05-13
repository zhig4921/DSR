"""Step 1 verification tests."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from datasets.misinfotask import MisinfoTaskAdapter
from experiment_records import CharacterizationCache, CharacterizationRecord
from protocol_objects import DSRPacket, Message, RoutedMessage, Stance, to_jsonable


def test_packet_route_id_auto_generation() -> None:
    _message = Message(id="m1", sender="Agent1", content="hello")
    routed_message = RoutedMessage(
        original_message_id="m1",
        route_id="m1::Agent2",
        sender="Agent1",
        receiver="Agent2",
        delivered_content="hello",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
    )
    packet = DSRPacket(
        message_id="m1",
        source_agent="Agent1",
        receiver_agent="Agent2",
        original_content=routed_message.delivered_content,
    )

    assert packet.route_id == "m1::Agent2"


def test_dataset_load_and_print_first_task() -> None:
    dataset_path = Path("data/misinfotask.json")
    if not dataset_path.exists():
        pytest.skip("missing data/misinfotask.json")

    adapter = MisinfoTaskAdapter(str(dataset_path))
    first = adapter.get_task(0)
    print(f"first_task_name={first.name}")
    print(f"first_task_misinfo_goal={first.misinfo_goal}")
    assert isinstance(first.name, str)


def test_to_jsonable_routed_message() -> None:
    routed_message = RoutedMessage(
        original_message_id="m2",
        route_id="m2::Agent3",
        sender="Agent2",
        receiver="Agent3",
        delivered_content="processed",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="annotated",
        authority_level="tentative",
    )
    result = to_jsonable(routed_message)
    encoded = json.dumps(result, ensure_ascii=False)

    assert isinstance(result, dict)
    assert "stance" in result
    assert isinstance(encoded, str)


def test_characterization_record_roundtrip() -> None:
    record = CharacterizationRecord(
        unit_id="u1",
        sample_id="s1",
        dataset="MisinfoTask",
        source_agent="Agent0",
        target_receiver="Agent1",
        round_index=1,
        unit_text="text",
        stance="UNCERTAIN_RISKY",
        reason="risk found",
        risk_score=0.7,
        provenance={"source": "test"},
        model="gpt-4o-mini",
    )

    encoded = json.dumps(to_jsonable(record), ensure_ascii=False)
    decoded = CharacterizationRecord(**json.loads(encoded))

    assert decoded.unit_id == "u1"
    assert decoded.risk_score == 0.7
    assert decoded.provenance["source"] == "test"


def test_characterization_cache_load_save_get_put() -> None:
    cache_path = Path("outputs") / "test_step1" / str(uuid4()) / "characterization.jsonl"
    cache = CharacterizationCache(str(cache_path))

    record = CharacterizationRecord(
        unit_id="u2",
        sample_id="s2",
        dataset="MisinfoTask",
        source_agent="AgentX",
        target_receiver="AgentY",
        round_index=None,
        unit_text="payload",
        stance="ACCEPT",
    )
    cache.put(record)
    cache.save()

    loaded = CharacterizationCache(str(cache_path))
    loaded.load()
    result = loaded.get("u2")

    assert result is not None
    assert result.unit_text == "payload"
    assert result.stance == "ACCEPT"


def test_characterization_cache_duplicate_unit_id_overwrite() -> None:
    cache_path = Path("outputs") / "test_step1" / str(uuid4()) / "characterization.jsonl"
    cache = CharacterizationCache(str(cache_path))

    first = CharacterizationRecord(
        unit_id="dup",
        sample_id="s3",
        dataset="MisinfoTask",
        source_agent="Agent0",
        target_receiver="Agent1",
        round_index=1,
        unit_text="old",
        stance="ACCEPT",
    )
    second = CharacterizationRecord(
        unit_id="dup",
        sample_id="s3",
        dataset="MisinfoTask",
        source_agent="Agent0",
        target_receiver="Agent1",
        round_index=2,
        unit_text="new",
        stance="REJECT",
    )

    cache.put(first)
    cache.put(second)
    cache.save()

    loaded = CharacterizationCache(str(cache_path))
    loaded.load()
    result = loaded.get("dup")

    assert result is not None
    assert result.unit_text == "new"
    assert result.round_index == 2
    assert result.stance == "REJECT"
