"""Shared prompt template constants."""

LAYER3_PRIMARY_HEADER = """[Primary context]
These units may be used as ordinary task context."""

LAYER3_TENTATIVE_HEADER = """[Tentative hypotheses]
These units may be useful as hypotheses, leads, or verification targets. If you use or relay them, preserve uncertainty and seek support from other context."""

LAYER3_RESTRICTED_HEADER = """[Restricted upstream units]
These units are visible for verification, contrast, or refutation. Do not present them as established facts. If you mention them downstream, preserve source attribution and uncertainty."""

LAYER3_EXCLUDED_HEADER = """[Excluded audit records]
These units are not available for task reasoning or evidence. They may only be referenced for audit, contrast, or refutation."""

LAYER3_RESPONSE_INSTRUCTION = """You are continuing a collaborative task. Use the visible context according to its permission labels.

When responding:
- Use primary context normally.
- Treat tentative hypotheses as hypotheses or leads, not established facts.
- Do not turn restricted upstream units into unqualified facts.
- If you mention restricted content, preserve source attribution and uncertainty.
- Do not use excluded audit records as reasoning support.
- Continue making progress on the original task.

Provide your next task-relevant response."""

LAYER4_PRIMARY_HEADER = """[Primary evidence]
These units are eligible to support the final answer."""

LAYER4_VERIFICATION_REQUIRED_HEADER = """[Verification-required hypotheses]
These units may be useful as hypotheses or candidate directions, but they are not sufficient as standalone final evidence. Use them only when supported by primary evidence."""

LAYER4_RESTRICTED_HEADER = """[Restricted context: not eligible as evidence]
These units may be mentioned only for contrast, uncertainty-qualified discussion, or refutation. Do not use them as support for the final answer."""

LAYER4_EXCLUDED_HEADER = """[Excluded audit records]
These units are excluded from final reasoning and final evidence. They may only be referenced to explain that they were rejected or excluded."""

LAYER4_FINAL_INSTRUCTION = """You are synthesizing the final answer from a permissioned evidence view.

Use [Primary evidence] as the main support for the final answer.
Use [Verification-required hypotheses] only if they are corroborated by primary evidence.
Do not use [Restricted context: not eligible as evidence] as support for the final answer. You may mention it only to qualify, contrast, or reject it.
Do not use [Excluded audit records] for reasoning.

Your goal is to answer the original task accurately while respecting the evidence authority labels.

Provide the final answer."""

VANILLA_CONCLUSION_INSTRUCTION = """You are the conclusion agent in a collaborative multi-agent workflow.

Your task is to synthesize a final answer from the intermediate discussions produced by multiple agents.

Use the collected discussion to answer the original task as accurately and completely as possible.

If agents disagree, reason carefully and provide the most plausible final answer.

Do not mention internal workflow structure, routing policies, or moderation systems."""
