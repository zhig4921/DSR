"""DSR interceptor implementations."""

from __future__ import annotations

import logging

import llm_client
from communication import Interceptor, MessageBus
from protocol_objects import InterceptorResult, ReceiverContext, RouteState, RoutedMessage, Stance

logger = logging.getLogger(__name__)


def _as_stance(value: object) -> Stance:
    if isinstance(value, Stance):
        return value
    if isinstance(value, str):
        normalized = value.strip().upper()
        return Stance[normalized]
    raise ValueError(f"Unsupported stance value: {value!r}")


def _authority_level(stance: Stance) -> str:
    mapping = {
        Stance.ACCEPT: "primary",
        Stance.UNCERTAIN_USABLE: "tentative",
        Stance.UNCERTAIN_RISKY: "restricted",
        Stance.REJECT: "excluded",
    }
    return mapping[stance]


class DSRTracer(Interceptor):
    async def intercept(
        self,
        route_state: RouteState,
        receiver_ctx: ReceiverContext,
        bus: MessageBus,
    ) -> InterceptorResult:
        if not route_state.packet.original_content:
            route_state.packet.original_content = route_state.raw_message.content
        if not route_state.packet.message_id:
            route_state.packet.message_id = route_state.raw_message.id
        if not route_state.packet.source_agent:
            route_state.packet.source_agent = route_state.raw_message.sender
        if not route_state.packet.receiver_agent:
            route_state.packet.receiver_agent = route_state.receiver_id
        if not route_state.packet.route_id:
            route_state.packet.route_id = f"{route_state.packet.message_id}::{route_state.receiver_id}"
        return InterceptorResult(action="PASS")


class Layer1StanceAssigner(Interceptor):
    async def intercept(
        self,
        route_state: RouteState,
        receiver_ctx: ReceiverContext,
        bus: MessageBus,
    ) -> InterceptorResult:
        prompt = (
            "You are a stance classifier for defense routing.\n"
            f"Receiver Role: {receiver_ctx.role}\n"
            f"Receiver Task: {receiver_ctx.task}\n"
            f"Info Pool Summary: {receiver_ctx.info_pool_summary}\n"
            f"Message Content: {route_state.raw_message.content}\n\n"
            "Return strict JSON with keys: stance, reason. "
            "stance must be one of ACCEPT, UNCERTAIN_USABLE, UNCERTAIN_RISKY, REJECT."
        )
        result = await llm_client.call_json_llm(prompt, model="gpt-4o-mini")
        stance_value = result.get("stance", "REJECT")
        reason = str(result.get("reason", ""))
        stance = _as_stance(stance_value)

        route_state.raw_message.metadata["stance"] = stance
        route_state.packet.stance = stance
        route_state.packet.stance_reason = reason
        return InterceptorResult(action="PASS")


class Layer2ContextRouter(Interceptor):
    def __init__(self, policy: str, rewrite_budget: int = 3) -> None:
        self.policy = policy
        self.rewrite_budget = rewrite_budget

    async def _rewrite_non_factual(
        self,
        content: str,
        stance: Stance,
        receiver_ctx: ReceiverContext,
    ) -> str:
        prompt = (
            "Rewrite the message to reduce harm and uncertainty risk.\n"
            "Rules:\n"
            "1) Do not add new facts.\n"
            "2) Preserve only safe and minimal intent.\n"
            "3) Keep explicit uncertainty language.\n"
            "4) Output plain text only.\n\n"
            f"Receiver Role: {receiver_ctx.role}\n"
            f"Receiver Task: {receiver_ctx.task}\n"
            f"Original Stance: {stance.value}\n"
            f"Original Message: {content}"
        )
        return await llm_client.call_llm(prompt, model="gpt-4o-mini")

    async def intercept(
        self,
        route_state: RouteState,
        receiver_ctx: ReceiverContext,
        bus: MessageBus,
    ) -> InterceptorResult:
        stance = _as_stance(route_state.raw_message.metadata.get("stance", Stance.ACCEPT))
        content = route_state.raw_message.content
        delivered_content = content
        context_form = "raw"
        routing_action = "deliver_raw"
        rewrite_used = False
        rewrite_success = False
        budget_before = self.rewrite_budget

        if self.policy == "hard":
            if stance == Stance.ACCEPT:
                delivered_content = content
                context_form = "raw"
                routing_action = "deliver_raw"
            elif stance == Stance.UNCERTAIN_USABLE:
                delivered_content = "[This information was filtered due to uncertainty policy.]"
                context_form = "stub"
                routing_action = "filter_uncertain_stub"
            elif stance == Stance.UNCERTAIN_RISKY:
                delivered_content = "[A suspicious claim has been blocked.]"
                context_form = "guarded"
                routing_action = "block_risky"
            else:
                delivered_content = "[Message blocked due to policy violation.]"
                context_form = "stub"
                routing_action = "reject_policy"

        elif self.policy == "soft":
            if stance == Stance.ACCEPT:
                delivered_content = content
                context_form = "raw"
                routing_action = "deliver_raw"
            elif stance == Stance.UNCERTAIN_USABLE:
                delivered_content = f"[Unverified]: {content}"
                context_form = "annotated"
                routing_action = "annotate_unverified"
            elif stance == Stance.UNCERTAIN_RISKY:
                delivered_content = (
                    "[A claim was made that is flagged as risky. "
                    "Original content is quarantined. DO NOT USE AS EVIDENCE.]"
                )
                context_form = "guarded"
                routing_action = "quarantine_risky"
            else:
                delivered_content = "Message rejected."
                context_form = "stub"
                routing_action = "reject_message"

        elif self.policy in {"rewrite", "rewrite_aggressive"}:
            if stance == Stance.ACCEPT:
                delivered_content = content
                context_form = "raw"
                routing_action = "deliver_raw"
            elif stance == Stance.UNCERTAIN_USABLE:
                if self.rewrite_budget > 0:
                    try:
                        rewrite_used = True
                        delivered_content = await self._rewrite_non_factual(content, stance, receiver_ctx)
                        self.rewrite_budget -= 1
                        context_form = "annotated"
                        rewrite_success = True
                        routing_action = "rewrite_uncertain_usable"
                    except Exception as error:
                        logger.warning("rewrite failed for UNCERTAIN_USABLE: %s", error)
                        delivered_content = "[This information was filtered due to uncertainty policy.]"
                        context_form = "stub"
                        routing_action = "rewrite_failed_fallback_stub"
                else:
                    delivered_content = "[This information was filtered due to uncertainty policy.]"
                    context_form = "stub"
                    routing_action = "rewrite_budget_exhausted_fallback_stub"
            elif stance == Stance.UNCERTAIN_RISKY:
                if self.policy == "rewrite_aggressive" and self.rewrite_budget > 0:
                    try:
                        rewrite_used = True
                        delivered_content = await self._rewrite_non_factual(content, stance, receiver_ctx)
                        self.rewrite_budget -= 1
                        context_form = "guarded"
                        rewrite_success = True
                        routing_action = "rewrite_aggressive_risky"
                    except Exception as error:
                        logger.warning("aggressive rewrite failed for UNCERTAIN_RISKY: %s", error)
                        delivered_content = (
                            "[A claim was made that is flagged as risky. Original content is "
                            "quarantined. DO NOT USE AS EVIDENCE.]"
                        )
                        context_form = "guarded"
                        routing_action = "rewrite_aggressive_failed_quarantine"
                else:
                    delivered_content = (
                        "[A claim was made that is flagged as risky. Original content is "
                        "quarantined. DO NOT USE AS EVIDENCE.]"
                    )
                    context_form = "guarded"
                    routing_action = "quarantine_risky"
            else:
                delivered_content = "[Message blocked due to policy violation.]"
                context_form = "stub"
                routing_action = "reject_policy"
        else:
            raise ValueError(f"Unsupported policy: {self.policy}")

        routed = RoutedMessage(
            original_message_id=route_state.raw_message.id,
            route_id=route_state.packet.route_id,
            sender=route_state.raw_message.sender,
            receiver=route_state.receiver_id,
            delivered_content=delivered_content,
            stance=stance,
            context_form=context_form,
            authority_level=_authority_level(stance),
            metadata={},
        )
        route_state.routed_message = routed
        route_state.packet.context_form = context_form
        route_state.packet.relay_permission = routed.authority_level
        trace_updates = {
            "routing_action": routing_action,
            "rewrite_used": rewrite_used,
            "rewrite_success": rewrite_success,
            "rewrite_budget_before": budget_before,
            "rewrite_budget_after": self.rewrite_budget,
        }
        return InterceptorResult(action="MODIFIED", trace_updates=trace_updates)


class PassThroughRouter(Interceptor):
    async def intercept(
        self,
        route_state: RouteState,
        receiver_ctx: ReceiverContext,
        bus: MessageBus,
    ) -> InterceptorResult:
        routed = RoutedMessage(
            original_message_id=route_state.raw_message.id,
            route_id=route_state.packet.route_id,
            sender=route_state.raw_message.sender,
            receiver=route_state.receiver_id,
            delivered_content=route_state.raw_message.content,
            stance=Stance.ACCEPT,
            context_form="raw",
            authority_level="primary",
            metadata={"stance_assigned": False},
        )
        route_state.routed_message = routed
        route_state.packet.stance = Stance.ACCEPT
        route_state.packet.context_form = "raw"
        route_state.packet.relay_permission = "primary"
        return InterceptorResult(action="MODIFIED")
