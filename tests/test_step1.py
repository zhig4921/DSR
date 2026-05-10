"""Step 1 verification tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datasets.misinfotask import MisinfoTaskAdapter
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
