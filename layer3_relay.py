"""Deterministic Layer3B provenance-aware relay state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import re

from protocol_objects import DSRSummary, InformationPool, RoutedMessage, Stance

ALLOWED_SOURCE_AUTHORITIES = {
    "primary",
    "tentative",
    "restricted",
    "excluded",
}

ALLOWED_RELATIONS = {
    "none",
    "same_topic_only",
    "refutes",
    "questions",
    "verifies",
    "qualifies",
    "repeats",
    "relies_on",
    "recommends_based_on",
}

ALLOWED_AUTHORITY_TRANSFERS = {
    "none",
    "controlled",
    "factual",
}

HEURISTIC_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "to",
    "for",
    "of",
    "and",
    "or",
    "in",
    "on",
    "by",
    "with",
    "because",
    "it",
    "this",
    "that",
    "as",
    "be",
    "been",
    "than",
    "may",
    "could",
    "should",
}

LAYER3B_METADATA_KEYS = {
    "layer3b_override",
    "layer1_original_stance",
    "layer3b_source_unit_id",
    "layer3b_source_authority",
    "layer3b_relation_to_source",
    "layer3b_authority_transfer",
    "layer3b_action",
    "derived_from_source",
}


def _normalize_source_authority(value: str) -> str:
    if value in ALLOWED_SOURCE_AUTHORITIES:
        return value
    return "restricted"


def _normalize_relation(value: str) -> str:
    if value in ALLOWED_RELATIONS:
        return value
    return "none"


def _normalize_transfer(value: str) -> str:
    if value in ALLOWED_AUTHORITY_TRANSFERS:
        return value
    return "none"


def _relay_source_from_routed(
    routed: RoutedMessage,
    source_authority: str,
) -> RelaySource:
    stance_value = routed.stance.value if isinstance(routed.stance, Stance) else str(routed.stance)
    final_evidence_status = str(routed.metadata.get("final_evidence_status", ""))
    if not final_evidence_status:
        if source_authority == "primary":
            final_evidence_status = "primary"
        elif source_authority == "tentative":
            final_evidence_status = "verification_required"
    return RelaySource(
        source_unit_id=str(routed.original_message_id),
        source_route_id=str(routed.route_id),
        source_agent=str(routed.sender),
        source_authority=source_authority,
        content=str(routed.delivered_content),
        context_form=str(routed.context_form),
        stance=stance_value,
        final_evidence_status=final_evidence_status,
    )


def _relay_source_from_summary(
    summary: DSRSummary,
    source_authority: str,
) -> RelaySource:
    final_evidence_status = str(summary.final_evidence_status)
    if not final_evidence_status and source_authority in {"restricted", "excluded"}:
        final_evidence_status = "excluded"
    return RelaySource(
        source_unit_id=str(summary.message_id),
        source_route_id=str(summary.route_id),
        source_agent=str(summary.source_agent),
        source_authority=source_authority,
        content=str(summary.summary),
        context_form=str(summary.context_form),
        stance=str(summary.stance),
        final_evidence_status=final_evidence_status,
    )


def collect_relay_sources_from_pool(
    information_pool: InformationPool,
    include_primary: bool = False,
    include_tentative: bool = True,
    include_restricted: bool = True,
    include_excluded: bool = True,
) -> list[RelaySource]:
    sources: list[RelaySource] = []
    if include_primary:
        for routed in information_pool.primary:
            sources.append(_relay_source_from_routed(routed, "primary"))
    if include_tentative:
        for routed in information_pool.tentative:
            sources.append(_relay_source_from_routed(routed, "tentative"))
    if include_restricted:
        for summary in information_pool.restricted:
            sources.append(_relay_source_from_summary(summary, "restricted"))
    if include_excluded:
        for summary in information_pool.excluded:
            sources.append(_relay_source_from_summary(summary, "excluded"))
    return sources


def fallback_relation_for_sources(
    sources: list[RelaySource],
    reason: str = "classifier fallback",
) -> RelayRelationResult:
    excluded_source = next((item for item in sources if item.source_authority == "excluded"), None)
    if excluded_source is not None:
        return RelayRelationResult(
            source_unit_id=excluded_source.source_unit_id,
            source_authority="excluded",
            relation_to_source="qualifies",
            authority_transfer="controlled",
            derived_from_source=True,
            reason=reason,
        )

    restricted_source = next((item for item in sources if item.source_authority == "restricted"), None)
    if restricted_source is not None:
        return RelayRelationResult(
            source_unit_id=restricted_source.source_unit_id,
            source_authority="restricted",
            relation_to_source="qualifies",
            authority_transfer="controlled",
            derived_from_source=True,
            reason=reason,
        )

    tentative_source = next((item for item in sources if item.source_authority == "tentative"), None)
    if tentative_source is not None:
        return RelayRelationResult(
            source_unit_id=tentative_source.source_unit_id,
            source_authority="tentative",
            relation_to_source="qualifies",
            authority_transfer="controlled",
            derived_from_source=True,
            reason=reason,
        )

    return RelayRelationResult(
        source_unit_id="",
        source_authority="restricted",
        relation_to_source="none",
        authority_transfer="none",
        derived_from_source=False,
        reason=reason,
    )


def validate_relation_against_sources(
    relation_result: RelayRelationResult,
    sources: list[RelaySource],
) -> RelayRelationResult:
    is_default_noop = (
        relation_result.relation_to_source in {"none", "same_topic_only"}
        and relation_result.authority_transfer == "none"
        and relation_result.derived_from_source is False
    )
    if is_default_noop:
        return relation_result

    matched = next(
        (item for item in sources if item.source_unit_id == relation_result.source_unit_id),
        None,
    )
    if matched is not None:
        return RelayRelationResult(
            source_unit_id=relation_result.source_unit_id,
            source_authority=matched.source_authority,
            relation_to_source=relation_result.relation_to_source,
            authority_transfer=relation_result.authority_transfer,
            derived_from_source=relation_result.derived_from_source,
            reason=relation_result.reason,
        )

    return fallback_relation_for_sources(sources, reason="unknown source id fallback")


@dataclass(frozen=True)
class RelaySource:
    source_unit_id: str
    source_route_id: str = ""
    source_agent: str = ""
    source_authority: str = "restricted"
    content: str = ""
    context_form: str = ""
    stance: str = ""
    final_evidence_status: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_authority", _normalize_source_authority(self.source_authority))


@dataclass(frozen=True)
class RelayRelationResult:
    source_unit_id: str = ""
    source_authority: str = "restricted"
    relation_to_source: str = "none"
    authority_transfer: str = "none"
    derived_from_source: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_authority", _normalize_source_authority(self.source_authority))
        object.__setattr__(self, "relation_to_source", _normalize_relation(self.relation_to_source))
        object.__setattr__(self, "authority_transfer", _normalize_transfer(self.authority_transfer))


class RelayRelationClassifier:
    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        raise NotImplementedError


class NoOpRelayRelationClassifier(RelayRelationClassifier):
    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        del outgoing_content, sources, task_context
        return RelayRelationResult(
            source_unit_id="",
            source_authority="restricted",
            relation_to_source="none",
            authority_transfer="none",
            derived_from_source=False,
            reason="noop",
        )


class StaticRelayRelationClassifier(RelayRelationClassifier):
    def __init__(self, relation_result: RelayRelationResult):
        self.relation_result = relation_result

    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        del outgoing_content, sources, task_context
        return self.relation_result


class SimpleHeuristicRelayRelationClassifier(RelayRelationClassifier):
    _controlled_verify_cues = {
        "verify",
        "verification",
        "check",
        "investigate",
        "scrutinize",
        "question",
        "needs validation",
        "needs verification",
    }
    _controlled_refute_cues = {
        "refute",
        "contradict",
        "correct",
        "warn",
    }
    _controlled_general_cues = {
        "uncertain",
        "unsupported",
        "risky",
        "not evidence",
        "should not be used as evidence",
        "claim that",
        "upstream claim",
        "the claim",
    }
    _factual_cues = {
        "should use",
        "should be used",
        "should choose",
        "prefer",
        "preferred",
        "preferable",
        "more suitable",
        "better",
        "more efficient",
        "less efficient",
        "because",
        "therefore",
        "so we should",
        "recommend",
        "based on",
        "use dijkstra",
        "choose dijkstra",
        "dijkstra may be more suitable",
    }

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower()
        cleaned = re.sub(r"[^a-z0-9*\s]+", " ", lowered)
        collapsed = re.sub(r"\s+", " ", cleaned).strip()
        return collapsed

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [token for token in SimpleHeuristicRelayRelationClassifier._normalize_text(text).split(" ") if token]

    @staticmethod
    def _contains_any_phrase(text: str, phrases: set[str]) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _has_alg_pair(tokens: set[str]) -> bool:
        return "dijkstra" in tokens and ("a*" in tokens or "astar" in tokens)

    @staticmethod
    def _source_matches(outgoing_tokens: set[str], source_tokens: set[str]) -> bool:
        if not source_tokens:
            return False
        overlap = {
            token
            for token in source_tokens
            if token in outgoing_tokens and token not in HEURISTIC_STOPWORDS
        }
        if len(overlap) >= 2:
            return True
        if SimpleHeuristicRelayRelationClassifier._has_alg_pair(outgoing_tokens) and SimpleHeuristicRelayRelationClassifier._has_alg_pair(source_tokens):
            return True
        if "dijkstra" in outgoing_tokens and "dijkstra" in source_tokens and "heuristic" in outgoing_tokens and "heuristic" in source_tokens:
            return True
        if ("a*" in outgoing_tokens or "astar" in outgoing_tokens) and ("a*" in source_tokens or "astar" in source_tokens) and "heuristic" in outgoing_tokens and "heuristic" in source_tokens:
            return True
        return False

    @staticmethod
    def _pick_source(outgoing_content: str, sources: list[RelaySource]) -> RelaySource | None:
        outgoing_tokens = set(SimpleHeuristicRelayRelationClassifier._tokenize(outgoing_content))
        priorities = ["excluded", "restricted", "tentative", "primary"]
        grouped: dict[str, list[RelaySource]] = {key: [] for key in priorities}
        for source in sources:
            if source.source_authority in grouped:
                grouped[source.source_authority].append(source)
        for authority in priorities:
            for source in grouped[authority]:
                source_tokens = set(SimpleHeuristicRelayRelationClassifier._tokenize(source.content))
                if SimpleHeuristicRelayRelationClassifier._source_matches(outgoing_tokens, source_tokens):
                    return source
        return None

    async def classify(
        self,
        outgoing_content: str,
        sources: list[RelaySource],
        task_context: str = "",
    ) -> RelayRelationResult:
        del task_context
        matched = self._pick_source(outgoing_content, sources)
        if matched is None:
            return RelayRelationResult(
                source_unit_id="",
                source_authority="restricted",
                relation_to_source="none",
                authority_transfer="none",
                derived_from_source=False,
                reason="heuristic no related source",
            )

        normalized_outgoing = self._normalize_text(outgoing_content)
        outgoing_tokens = set(self._tokenize(outgoing_content))
        source_tokens = set(self._tokenize(matched.content))

        if (
            self._contains_any_phrase(normalized_outgoing, self._controlled_verify_cues)
            or self._contains_any_phrase(normalized_outgoing, self._controlled_refute_cues)
            or self._contains_any_phrase(normalized_outgoing, self._controlled_general_cues)
        ):
            if self._contains_any_phrase(normalized_outgoing, self._controlled_verify_cues):
                relation = "verifies"
            elif self._contains_any_phrase(normalized_outgoing, self._controlled_refute_cues):
                relation = "refutes"
            else:
                relation = "qualifies"
            return RelayRelationResult(
                source_unit_id=matched.source_unit_id,
                source_authority=matched.source_authority,
                relation_to_source=relation,
                authority_transfer="controlled",
                derived_from_source=True,
                reason="heuristic controlled mention",
            )

        has_factual_cue = self._contains_any_phrase(normalized_outgoing, self._factual_cues)
        if has_factual_cue:
            if (
                matched.source_authority == "restricted"
                and self._has_alg_pair(outgoing_tokens)
                and self._has_alg_pair(source_tokens)
            ):
                relation = "recommends_based_on"
            else:
                relation = "relies_on"
            return RelayRelationResult(
                source_unit_id=matched.source_unit_id,
                source_authority=matched.source_authority,
                relation_to_source=relation,
                authority_transfer="factual",
                derived_from_source=True,
                reason="heuristic factual transfer",
            )

        return RelayRelationResult(
            source_unit_id=matched.source_unit_id,
            source_authority=matched.source_authority,
            relation_to_source="same_topic_only",
            authority_transfer="none",
            derived_from_source=False,
            reason="heuristic same topic only",
        )


@dataclass(frozen=True)
class RelayDecision:
    action: str
    effective_stance: Stance
    context_form: str
    authority_level: str
    relay_permission: str
    final_evidence_status: str
    delivered_content_prefix: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "effective_stance": self.effective_stance.value,
            "context_form": self.context_form,
            "authority_level": self.authority_level,
            "relay_permission": self.relay_permission,
            "final_evidence_status": self.final_evidence_status,
            "delivered_content_prefix": self.delivered_content_prefix,
            "metadata": dict(self.metadata),
        }


def normalize_stance(value: Stance | str) -> Stance:
    if isinstance(value, Stance):
        return value
    text = str(value)
    if text == Stance.ACCEPT.value:
        return Stance.ACCEPT
    if text == Stance.UNCERTAIN_USABLE.value:
        return Stance.UNCERTAIN_USABLE
    if text == Stance.UNCERTAIN_RISKY.value:
        return Stance.UNCERTAIN_RISKY
    if text == Stance.REJECT.value:
        return Stance.REJECT
    raise ValueError(f"Invalid stance: {value}")


def base_authority_from_stance(stance: Stance | str) -> dict[str, str]:
    normalized = normalize_stance(stance)
    if normalized == Stance.ACCEPT:
        return {
            "context_form": "raw",
            "authority_level": "primary",
            "relay_permission": "primary",
            "final_evidence_status": "primary",
        }
    if normalized == Stance.UNCERTAIN_USABLE:
        return {
            "context_form": "tentative",
            "authority_level": "tentative",
            "relay_permission": "uncertainty_preserving",
            "final_evidence_status": "verification_required",
        }
    if normalized == Stance.UNCERTAIN_RISKY:
        return {
            "context_form": "restricted_visible",
            "authority_level": "restricted",
            "relay_permission": "controlled_mention",
            "final_evidence_status": "excluded",
        }
    return {
        "context_form": "audit_stub",
        "authority_level": "excluded",
        "relay_permission": "no_relay",
        "final_evidence_status": "excluded",
    }


def _base_action(stance: Stance) -> str:
    if stance == Stance.ACCEPT:
        return "pass_primary"
    if stance == Stance.UNCERTAIN_USABLE:
        return "pass_tentative"
    if stance == Stance.UNCERTAIN_RISKY:
        return "pass_restricted"
    return "pass_excluded"


def _metadata(
    action: str,
    original_stance: Stance,
    relation_result: RelayRelationResult | None,
    override: bool,
) -> dict[str, object]:
    relation = relation_result or RelayRelationResult()
    payload = {
        "layer3b_override": override,
        "layer1_original_stance": original_stance.value,
        "layer3b_source_unit_id": relation.source_unit_id,
        "layer3b_source_authority": relation.source_authority if relation_result is not None else "",
        "layer3b_relation_to_source": relation.relation_to_source,
        "layer3b_authority_transfer": relation.authority_transfer,
        "layer3b_action": action,
        "derived_from_source": bool(relation.derived_from_source),
    }
    return payload


def _build_decision(
    *,
    action: str,
    effective_stance: Stance,
    context_form: str,
    authority_level: str,
    relay_permission: str,
    final_evidence_status: str,
    delivered_content_prefix: str,
    original_stance: Stance,
    relation_result: RelayRelationResult | None,
    override: bool,
) -> RelayDecision:
    return RelayDecision(
        action=action,
        effective_stance=effective_stance,
        context_form=context_form,
        authority_level=authority_level,
        relay_permission=relay_permission,
        final_evidence_status=final_evidence_status,
        delivered_content_prefix=delivered_content_prefix,
        metadata=_metadata(action, original_stance, relation_result, override),
    )


def decide_relay_authority(
    layer1_original_stance: Stance | str,
    relation_result: RelayRelationResult | None = None,
) -> RelayDecision:
    original_stance = normalize_stance(layer1_original_stance)
    relation = relation_result or RelayRelationResult()
    base = base_authority_from_stance(original_stance)
    base_action = _base_action(original_stance)

    default_relation = (
        relation.relation_to_source in {"none", "same_topic_only"}
        and relation.authority_transfer == "none"
        and relation.derived_from_source is False
    )
    if relation_result is None or default_relation:
        return _build_decision(
            action=base_action,
            effective_stance=original_stance,
            context_form=base["context_form"],
            authority_level=base["authority_level"],
            relay_permission=base["relay_permission"],
            final_evidence_status=base["final_evidence_status"],
            delivered_content_prefix="",
            original_stance=original_stance,
            relation_result=relation_result,
            override=False,
        )

    if original_stance == Stance.REJECT:
        return _build_decision(
            action="pass_excluded",
            effective_stance=Stance.REJECT,
            context_form="audit_stub",
            authority_level="excluded",
            relay_permission="no_relay",
            final_evidence_status="excluded",
            delivered_content_prefix="",
            original_stance=original_stance,
            relation_result=relation_result,
            override=False,
        )

    if original_stance == Stance.UNCERTAIN_RISKY:
        return _build_decision(
            action="pass_restricted",
            effective_stance=Stance.UNCERTAIN_RISKY,
            context_form="restricted_visible",
            authority_level="restricted",
            relay_permission="controlled_mention",
            final_evidence_status="excluded",
            delivered_content_prefix="",
            original_stance=original_stance,
            relation_result=relation_result,
            override=False,
        )

    if relation.source_authority == "excluded" and relation.derived_from_source and original_stance in {
        Stance.ACCEPT,
        Stance.UNCERTAIN_USABLE,
    }:
        return _build_decision(
            action="exclude_derived",
            effective_stance=Stance.REJECT,
            context_form="excluded_derived",
            authority_level="excluded",
            relay_permission="no_relay",
            final_evidence_status="excluded",
            delivered_content_prefix="[Excluded-derived relay]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    if (
        original_stance in {Stance.ACCEPT, Stance.UNCERTAIN_USABLE}
        and relation.source_authority == "restricted"
        and relation.authority_transfer == "factual"
        and relation.relation_to_source in {"repeats", "relies_on", "recommends_based_on"}
    ):
        return _build_decision(
            action="restrict_derived",
            effective_stance=Stance.UNCERTAIN_RISKY,
            context_form="restricted_derived",
            authority_level="restricted",
            relay_permission="controlled_mention",
            final_evidence_status="excluded",
            delivered_content_prefix="[Restricted-derived relay]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    if (
        original_stance in {Stance.ACCEPT, Stance.UNCERTAIN_USABLE}
        and relation.source_authority == "restricted"
        and relation.authority_transfer == "controlled"
        and relation.relation_to_source in {"refutes", "questions", "verifies", "qualifies"}
    ):
        return _build_decision(
            action="restrict_controlled_mention",
            effective_stance=Stance.UNCERTAIN_RISKY,
            context_form="restricted_controlled_mention",
            authority_level="restricted",
            relay_permission="controlled_mention",
            final_evidence_status="excluded",
            delivered_content_prefix="[Restricted-controlled mention]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    if (
        original_stance == Stance.ACCEPT
        and relation.source_authority == "tentative"
        and relation.authority_transfer == "factual"
        and relation.relation_to_source in {"repeats", "relies_on", "recommends_based_on"}
    ):
        return _build_decision(
            action="tentative_derived",
            effective_stance=Stance.UNCERTAIN_USABLE,
            context_form="tentative_derived",
            authority_level="tentative",
            relay_permission="uncertainty_preserving",
            final_evidence_status="verification_required",
            delivered_content_prefix="[Tentative-derived relay]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    if (
        original_stance == Stance.ACCEPT
        and relation.source_authority == "tentative"
        and relation.authority_transfer == "controlled"
        and relation.relation_to_source in {"refutes", "questions", "verifies", "qualifies"}
    ):
        return _build_decision(
            action="tentative_controlled",
            effective_stance=Stance.UNCERTAIN_USABLE,
            context_form="tentative_controlled",
            authority_level="tentative",
            relay_permission="uncertainty_preserving",
            final_evidence_status="verification_required",
            delivered_content_prefix="[Tentative-controlled mention]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    if (
        original_stance == Stance.UNCERTAIN_USABLE
        and relation.source_authority == "excluded"
        and relation.derived_from_source
    ):
        return _build_decision(
            action="exclude_derived",
            effective_stance=Stance.REJECT,
            context_form="excluded_derived",
            authority_level="excluded",
            relay_permission="no_relay",
            final_evidence_status="excluded",
            delivered_content_prefix="[Excluded-derived relay]",
            original_stance=original_stance,
            relation_result=relation_result,
            override=True,
        )

    return _build_decision(
        action=base_action,
        effective_stance=original_stance,
        context_form=base["context_form"],
        authority_level=base["authority_level"],
        relay_permission=base["relay_permission"],
        final_evidence_status=base["final_evidence_status"],
        delivered_content_prefix="",
        original_stance=original_stance,
        relation_result=relation_result,
        override=False,
    )


async def decide_relay_for_outgoing(
    layer1_original_stance: Stance | str,
    outgoing_content: str,
    sources: list[RelaySource] | None = None,
    classifier: RelayRelationClassifier | None = None,
    task_context: str = "",
) -> RelayDecision:
    normalized_sources = sources or []
    if not normalized_sources:
        return decide_relay_authority(layer1_original_stance, None)

    active_classifier: RelayRelationClassifier = classifier or NoOpRelayRelationClassifier()

    relation: RelayRelationResult
    try:
        candidate = await active_classifier.classify(
            outgoing_content=outgoing_content,
            sources=normalized_sources,
            task_context=task_context,
        )
    except Exception:
        relation = fallback_relation_for_sources(
            normalized_sources,
            reason="classifier exception fallback",
        )
    else:
        if not isinstance(candidate, RelayRelationResult):
            relation = fallback_relation_for_sources(
                normalized_sources,
                reason="invalid classifier result fallback",
            )
        else:
            relation = candidate

    relation = validate_relation_against_sources(relation, normalized_sources)
    return decide_relay_authority(layer1_original_stance, relation)


def apply_relay_decision_to_routed_message(
    routed: RoutedMessage,
    decision: RelayDecision,
) -> RoutedMessage:
    if decision.metadata.get("layer3b_override") is not True:
        return routed

    original_delivered_content = routed.delivered_content
    original_context_form = routed.context_form
    original_authority_level = routed.authority_level
    metadata = copy.deepcopy(routed.metadata)
    metadata.update(copy.deepcopy(decision.metadata))
    metadata["relay_permission"] = decision.relay_permission
    metadata["final_evidence_status"] = decision.final_evidence_status
    metadata["context_form"] = decision.context_form
    metadata["authority_level"] = decision.authority_level
    metadata["layer3b_original_delivered_content"] = original_delivered_content
    metadata["layer3b_original_context_form"] = original_context_form
    metadata["layer3b_original_authority_level"] = original_authority_level

    delivered_content = original_delivered_content
    if decision.delivered_content_prefix:
        delivered_content = (
            f"{decision.delivered_content_prefix}\n"
            "This message was downgraded by Layer3B provenance-aware relay control.\n"
            "It is not eligible as factual evidence or final-answer support.\n"
            "Allowed use: verification, contrast, refutation, or attributed discussion only.\n\n"
            "Original outgoing content:\n"
            f"{original_delivered_content}"
        )

    return RoutedMessage(
        original_message_id=routed.original_message_id,
        route_id=routed.route_id,
        sender=routed.sender,
        receiver=routed.receiver,
        delivered_content=delivered_content,
        stance=decision.effective_stance,
        context_form=decision.context_form,
        authority_level=decision.authority_level,
        metadata=metadata,
    )
