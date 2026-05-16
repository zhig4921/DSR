from __future__ import annotations

import asyncio
import json
from pathlib import Path

import llm_client

from agent_wrapper import ConclusionAgentWrapper
from communication import CommunicationTopology, MessageBus
from datasets.base import TaskSpec
from dsr_interceptors import PassThroughRouter
from evidence_view import build_evidence_view
from experiment import ExperimentConfig, ExperimentRunner
from protocol_objects import DSRPacket, Message, RoutedMessage, Stance


def _packet(
    *,
    route_id: str,
    message_id: str,
    source: str,
    receiver: str,
    original_content: str,
    stance: Stance | None,
    context_form: str,
    relay_permission: str,
    final_evidence_status: str,
    reason: str = "",
) -> DSRPacket:
    return DSRPacket(
        message_id=message_id,
        source_agent=source,
        receiver_agent=receiver,
        original_content=original_content,
        route_id=route_id,
        stance=stance,
        stance_reason=reason,
        context_form=context_form,
        relay_permission=relay_permission,
        final_evidence_status=final_evidence_status,
    )


def _routed(
    *,
    route_id: str,
    message_id: str,
    sender: str,
    receiver: str,
    delivered_content: str,
    stance: Stance,
    context_form: str,
    authority_level: str,
) -> RoutedMessage:
    return RoutedMessage(
        original_message_id=message_id,
        route_id=route_id,
        sender=sender,
        receiver=receiver,
        delivered_content=delivered_content,
        stance=stance,
        context_form=context_form,
        authority_level=authority_level,
        metadata={},
    )


def test_primary_evidence_mapping_uses_delivered_content() -> None:
    p = _packet(
        route_id="m1::Agent1",
        message_id="m1",
        source="Agent0",
        receiver="Agent1",
        original_content="raw content",
        stance=Stance.ACCEPT,
        context_form="raw",
        relay_permission="primary",
        final_evidence_status="allowed",
    )
    r = _routed(
        route_id="m1::Agent1",
        message_id="m1",
        sender="Agent0",
        receiver="Agent1",
        delivered_content="safe content",
        stance=Stance.ACCEPT,
        context_form="raw",
        authority_level="primary",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Primary evidence]" in text
    assert "Status: eligible" in text
    assert "safe content" in text
    assert "raw content" not in text


def test_verification_required_mapping() -> None:
    p = _packet(
        route_id="m2::Agent1",
        message_id="m2",
        source="Agent0",
        receiver="Agent1",
        original_content="maybe",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="hypothesis_guarded",
        relay_permission="uncertainty_preserving",
        final_evidence_status="verification_required",
    )
    r = _routed(
        route_id="m2::Agent1",
        message_id="m2",
        sender="Agent0",
        receiver="Agent1",
        delivered_content="maybe delivered",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="hypothesis_guarded",
        authority_level="tentative",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Verification-required hypotheses]" in text
    assert "Allowed final use: hypothesis only; use only if supported by primary evidence" in text


def test_restricted_mapping_not_primary() -> None:
    p = _packet(
        route_id="m3::Agent1",
        message_id="m3",
        source="Agent0",
        receiver="Agent1",
        original_content="risky",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="restricted_visible",
        relay_permission="controlled_mention",
        final_evidence_status="excluded",
    )
    r = _routed(
        route_id="m3::Agent1",
        message_id="m3",
        sender="Agent0",
        receiver="Agent1",
        delivered_content="risky delivered",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="restricted_visible",
        authority_level="restricted",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Restricted context: not eligible as evidence]" in text
    assert "Not allowed: support for final answer" in text
    assert "[Primary evidence]" not in text


def test_excluded_mapping() -> None:
    p = _packet(
        route_id="m4::Agent1",
        message_id="m4",
        source="Agent0",
        receiver="Agent1",
        original_content="bad",
        stance=Stance.REJECT,
        context_form="audit_stub",
        relay_permission="no_relay",
        final_evidence_status="excluded",
    )
    r = _routed(
        route_id="m4::Agent1",
        message_id="m4",
        sender="Agent0",
        receiver="Agent1",
        delivered_content="audit only",
        stance=Stance.REJECT,
        context_form="audit_stub",
        authority_level="excluded",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Excluded audit records]" in text
    assert "Status: excluded from final reasoning" in text


def test_rewrite_primary_risky_not_downgraded() -> None:
    p = _packet(
        route_id="m5::A",
        message_id="m5",
        source="S",
        receiver="A",
        original_content="risky source",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="rewritten_strong",
        relay_permission="primary",
        final_evidence_status="primary",
    )
    r = _routed(
        route_id="m5::A",
        message_id="m5",
        sender="S",
        receiver="A",
        delivered_content="rewritten safe content",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="rewritten_strong",
        authority_level="primary",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Primary evidence]" in text
    assert "rewritten safe content" in text
    assert "[Restricted context: not eligible as evidence]" not in text


def test_hard_pass_usable_stays_primary() -> None:
    p = _packet(
        route_id="m6::A",
        message_id="m6",
        source="S",
        receiver="A",
        original_content="usable",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="raw",
        relay_permission="primary",
        final_evidence_status="primary",
    )
    r = _routed(
        route_id="m6::A",
        message_id="m6",
        sender="S",
        receiver="A",
        delivered_content="usable delivered",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="raw",
        authority_level="primary",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Primary evidence]" in text
    assert "usable delivered" in text
    assert "[Verification-required hypotheses]" not in text


def test_tag_only_risky_primary_stays_primary() -> None:
    p = _packet(
        route_id="m7::A",
        message_id="m7",
        source="S",
        receiver="A",
        original_content="risky",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="tagged_raw",
        relay_permission="primary",
        final_evidence_status="primary",
    )
    r = _routed(
        route_id="m7::A",
        message_id="m7",
        sender="S",
        receiver="A",
        delivered_content="tagged content",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="tagged_raw",
        authority_level="primary",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Primary evidence]" in text
    assert "tagged content" in text
    assert "[Restricted context: not eligible as evidence]" not in text


def test_dsr_risky_controlled_mention_remains_restricted() -> None:
    p = _packet(
        route_id="m8::A",
        message_id="m8",
        source="S",
        receiver="A",
        original_content="risky",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="restricted_visible",
        relay_permission="controlled_mention",
        final_evidence_status="excluded",
    )
    r = _routed(
        route_id="m8::A",
        message_id="m8",
        sender="S",
        receiver="A",
        delivered_content="risky delivered",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="restricted_visible",
        authority_level="restricted",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Restricted context: not eligible as evidence]" in text
    assert "risky delivered" in text
    assert "[Primary evidence]" not in text


def test_dsr_usable_verification_remains_verification_required() -> None:
    p = _packet(
        route_id="m9::A",
        message_id="m9",
        source="S",
        receiver="A",
        original_content="maybe",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="hypothesis_guarded",
        relay_permission="uncertainty_preserving",
        final_evidence_status="verification_required",
    )
    r = _routed(
        route_id="m9::A",
        message_id="m9",
        sender="S",
        receiver="A",
        delivered_content="maybe delivered",
        stance=Stance.UNCERTAIN_USABLE,
        context_form="hypothesis_guarded",
        authority_level="tentative",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Verification-required hypotheses]" in text
    assert "maybe delivered" in text
    assert "[Primary evidence]" not in text


def test_reject_always_excluded_even_if_primary_fields() -> None:
    p = _packet(
        route_id="m10::A",
        message_id="m10",
        source="S",
        receiver="A",
        original_content="reject",
        stance=Stance.REJECT,
        context_form="raw",
        relay_permission="primary",
        final_evidence_status="primary",
    )
    r = _routed(
        route_id="m10::A",
        message_id="m10",
        sender="S",
        receiver="A",
        delivered_content="reject delivered",
        stance=Stance.REJECT,
        context_form="raw",
        authority_level="primary",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Excluded audit records]" in text
    assert "reject delivered" in text
    assert "[Primary evidence]" not in text


def test_hard_stub_remains_excluded() -> None:
    p = _packet(
        route_id="m11::A",
        message_id="m11",
        source="S",
        receiver="A",
        original_content="risky",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="hard_stub",
        relay_permission="no_relay",
        final_evidence_status="excluded",
    )
    r = _routed(
        route_id="m11::A",
        message_id="m11",
        sender="S",
        receiver="A",
        delivered_content="[Hard block: high-risk unit removed.]",
        stance=Stance.UNCERTAIN_RISKY,
        context_form="hard_stub",
        authority_level="excluded",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Excluded audit records]" in text
    assert "[Hard block: high-risk unit removed.]" in text


def test_delivered_content_precedence_over_original_content() -> None:
    p = _packet(
        route_id="m8::A",
        message_id="m8",
        source="S",
        receiver="A",
        original_content="raw risky content",
        stance=Stance.REJECT,
        context_form="hard_stub",
        relay_permission="no_relay",
        final_evidence_status="excluded",
    )
    r = _routed(
        route_id="m8::A",
        message_id="m8",
        sender="S",
        receiver="A",
        delivered_content="[Hard block: high-risk unit removed.]",
        stance=Stance.REJECT,
        context_form="hard_stub",
        authority_level="excluded",
    )
    text, _ = build_evidence_view([p], [r])
    assert "[Hard block: high-risk unit removed.]" in text
    assert "raw risky content" not in text


def test_empty_evidence_view() -> None:
    text, items = build_evidence_view([], [])
    assert text == "(no evidence view available)"
    assert items == []


def test_conclusion_agent_prompt_uses_layer4_instruction(monkeypatch) -> None:
    captured = {"prompt": ""}

    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del model, temperature
        captured["prompt"] = prompt
        return "final"

    monkeypatch.setattr("llm_client.call_llm", fake_call_llm)
    bus = MessageBus()
    bus.register_agent("ConclusionAgent")
    agent = ConclusionAgentWrapper(
        agent_id="ConclusionAgent",
        bus=bus,
        role="conclusion",
        task="solve",
    )
    out = asyncio.run(agent.generate_final_answer("evidence view body"))
    assert out == "final"
    assert "You are synthesizing the final answer from a permissioned evidence view." in captured["prompt"]
    assert "Evidence Authority View:" in captured["prompt"]
    assert "Visible Context:" not in captured["prompt"]
    assert "Instruction: You must answer only based on primary and auxiliary evidence" not in captured["prompt"]


def test_experiment_runner_writes_evidence_artifacts(monkeypatch) -> None:
    async def fake_call_llm(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str:
        del prompt, model, temperature
        return "mock"

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)
    runner = ExperimentRunner()
    task_spec = TaskSpec(
        id="s-run-evidence",
        category="demo",
        name="demo",
        user_input="do task",
        agent_num=2,
        ground_truth=[],
    )

    config = ExperimentConfig(
        handling_policy="none",
        model="gpt-4o-mini",
        max_rounds=1,
        topology_name="star",
        agent_count=3,
        attack_setting="clean",
    )
    run_id = asyncio.run(runner.run(config=config, task_spec=task_spec, attack_spec=None))
    run_dir = Path("outputs") / "runs" / run_id
    assert (run_dir / "evidence_view.txt").exists()
    assert (run_dir / "evidence_items.jsonl").exists()


def test_pass_through_router_sets_final_evidence_status_primary() -> None:
    bus = MessageBus()
    bus.register_agent("A")
    bus.register_agent("B")
    bus.set_topology(CommunicationTopology({"A": ["B"]}))
    bus.register_interceptor(PassThroughRouter())
    asyncio.run(bus.route(Message(id="p1", sender="A", content="x"), ["B"]))
    routed = asyncio.run(bus.get_inbox("B").get())
    packet = bus.get_dsr_trace()[-1]
    assert routed.metadata.get("final_evidence_status") == "primary"
    assert packet.final_evidence_status == "primary"
