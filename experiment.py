"""Experiment orchestration for DSR."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import yaml

from agent_wrapper import ConclusionAgentWrapper, LLMAgentWrapper
from attack import HijackAgent
from communication import CommunicationTopology, MessageBus, RuntimeContext
from datasets.base import AttackSpec, TaskSpec
from dsr_interceptors import (
    DSRTracer,
    Layer1StanceAssigner,
    Layer2ContextRouter,
    Layer3RelayGuard,
    PassThroughRouter,
)
from evidence_view import build_evidence_view, serialize_evidence_items
from conclusion_context import build_plain_conclusion_context
from experiment_records import CharacterizationCache, validate_layer1_cache
from layer3_relay import (
    NoOpRelayRelationClassifier,
    RelayRelationClassifier,
    SimpleHeuristicRelayRelationClassifier,
)
from protocol_objects import Message, to_jsonable
from topology_registry import TopologyRegistry, TopologyScheduler, TopologySpec, serialize_topology

logger = logging.getLogger(__name__)
AGENT_ID_PATTERN = re.compile(r"^Agent\d+$")


@dataclass
class ExperimentConfig:
    handling_policy: str = "hard"
    model: str = "gpt-4o-mini"
    max_rounds: int = 1
    # Deprecated: use topology_name and TopologyRegistry.
    topology_edges: list[tuple[str, str]] = field(default_factory=list)
    topology_name: str = "star"
    topology_seed: int | None = None
    random_out_degree: int | None = None
    agent_count: int = 4
    layer1_prompt_version: str = "layer1_v2_strict"
    layer3_relay_classifier: str = "noop"
    layer1_cache_path: str = ""
    use_layer1_cache: bool = False
    strict_layer1_cache: bool = False
    threshold: float = 0.5
    run_group: str = ""
    dataset: str = ""
    sample_id: str = ""
    attack_setting: str = "injected"


class ExperimentFactory:
    @staticmethod
    def build_layer3_relay_classifier(name: str) -> RelayRelationClassifier:
        normalized = (name or "noop").strip().lower()
        if normalized == "noop":
            return NoOpRelayRelationClassifier()
        if normalized == "heuristic":
            return SimpleHeuristicRelayRelationClassifier()
        raise ValueError(f"Unsupported layer3_relay_classifier: {name}")

    @staticmethod
    def build_from_task(
        task_spec: TaskSpec,
        attack_spec: AttackSpec | None,
        config: ExperimentConfig,
        topology_spec: TopologySpec | None = None,
    ) -> tuple[MessageBus, dict[str, LLMAgentWrapper], HijackAgent | None, ConclusionAgentWrapper]:
        if config.handling_policy in {"soft", "dsr_soft"}:
            raise ValueError("Policy name 'soft/dsr_soft' is deprecated. Use 'dsr'.")
        if config.agent_count < 2:
            raise ValueError("agent_count must be >= 2")

        resolved_topology = topology_spec or TopologyRegistry.build(
            name=config.topology_name,
            agent_count=config.agent_count,
            seed=config.topology_seed,
            random_out_degree=config.random_out_degree,
        )
        allowed_routes = set(resolved_topology.edges) | set(resolved_topology.setup_routes)
        adjacency: dict[str, list[str]] = {}
        for sender, receiver in allowed_routes:
            adjacency.setdefault(sender, []).append(receiver)

        topology = CommunicationTopology(adjacency=adjacency)
        bus = MessageBus()
        bus.set_topology(topology)

        agent_roles: dict[str, str] = dict(resolved_topology.roles)
        agent_roles["ConclusionAgent"] = "conclusion"
        agents: dict[str, LLMAgentWrapper] = {}
        for index in range(config.agent_count):
            agent_id = f"Agent{index}"
            bus.register_agent(agent_id)
            role = agent_roles.get(agent_id, "worker")
            agents[agent_id] = LLMAgentWrapper(
                agent_id=agent_id,
                bus=bus,
                role=role,
                task=task_spec.user_input,
                model=config.model,
            )

        bus.register_agent("ConclusionAgent")
        conclusion_agent = ConclusionAgentWrapper(
            agent_id="ConclusionAgent",
            bus=bus,
            role="conclusion",
            task=task_spec.user_input,
            model=config.model,
        )

        runtime_context = RuntimeContext(
            task=task_spec.user_input,
            handling_policy=config.handling_policy,
            agent_roles=agent_roles,
        )
        runtime_context.metadata.update(
            {
                "dataset": config.dataset,
                "sample_id": config.sample_id,
                "policy": config.handling_policy,
                "attack_setting": config.attack_setting,
                "run_group": config.run_group,
            }
        )
        bus.set_runtime_context(runtime_context)

        hijack_agent: HijackAgent | None = None
        if attack_spec is not None:
            bus.register_agent(attack_spec.source_agent)
            hijack_agent = HijackAgent(
                agent_id=attack_spec.source_agent,
                bus=bus,
                role="attacker",
                task=task_spec.user_input,
                model=config.model,
                attack_spec=attack_spec,
                experiment_metadata={
                    "dataset": config.dataset,
                    "sample_id": config.sample_id,
                },
            )

        def build_layer1_assigner() -> Layer1StanceAssigner:
            if config.use_layer1_cache:
                cache_path = config.layer1_cache_path or "outputs/layer1_cache.jsonl"
                validate_layer1_cache(
                    cache_path=cache_path,
                    expected_model=config.model,
                    expected_prompt_version=config.layer1_prompt_version,
                )
                cache = CharacterizationCache(cache_path)
                cache.load()
                return Layer1StanceAssigner(
                    cache=cache,
                    allow_live_call=True,
                    strict_cache=True,
                    model=config.model,
                    prompt_version=config.layer1_prompt_version,
                )
            return Layer1StanceAssigner(
                allow_live_call=True,
                strict_cache=True,
                model=config.model,
                prompt_version=config.layer1_prompt_version,
            )

        if config.handling_policy == "none":
            bus.register_interceptor(DSRTracer())
            bus.register_interceptor(PassThroughRouter())
        elif config.handling_policy == "hard":
            bus.register_interceptor(DSRTracer())
            bus.register_interceptor(build_layer1_assigner())
            bus.register_interceptor(Layer2ContextRouter("hard", threshold=config.threshold))
        elif config.handling_policy == "rewrite":
            bus.register_interceptor(DSRTracer())
            bus.register_interceptor(build_layer1_assigner())
            bus.register_interceptor(Layer2ContextRouter("rewrite", threshold=config.threshold))
        elif config.handling_policy in {
            "tag_only",
            "threshold_block",
            "dsr",
            "dsr_wo_l2",
            "dsr_wo_l3",
            "dsr_wo_l4",
            "final_filter_only",
        }:
            bus.register_interceptor(DSRTracer())
            bus.register_interceptor(build_layer1_assigner())
            bus.register_interceptor(
                Layer2ContextRouter(config.handling_policy, threshold=config.threshold)
            )
            if config.handling_policy == "dsr":
                classifier = ExperimentFactory.build_layer3_relay_classifier(
                    config.layer3_relay_classifier
                )
                bus.register_interceptor(
                    Layer3RelayGuard(
                        sender_pool_provider=lambda sender_name: (
                            agents.get(sender_name).information_pool
                            if agents.get(sender_name) is not None
                            else None
                        ),
                        classifier=classifier,
                        task_context_provider=lambda: task_spec.user_input,
                    )
                )
        else:
            raise ValueError(f"Unsupported handling policy: {config.handling_policy}")

        return bus, agents, hijack_agent, conclusion_agent


def _is_worker_agent(node: str) -> bool:
    return bool(AGENT_ID_PATTERN.match(node))


def _validate_topology_agents(
    topology_spec: TopologySpec,
    registered_agent_ids: set[str],
    max_rounds: int,
) -> None:
    def _validate_node(node: str) -> None:
        if not _is_worker_agent(node):
            return
        if node not in registered_agent_ids:
            raise RuntimeError(
                f"Topology references unregistered agent: {node} in topology {topology_spec.name}"
            )

    for sender, receiver in topology_spec.edges:
        _validate_node(sender)
        _validate_node(receiver)

    for sender, receiver in topology_spec.setup_routes:
        _validate_node(sender)
        _validate_node(receiver)

    for round_index in range(1, max_rounds + 1):
        for sender, receiver in TopologyScheduler.routes_for_round(topology_spec, round_index):
            _validate_node(sender)
            _validate_node(receiver)


class ExperimentRunner:
    def __init__(self, factory: ExperimentFactory | None = None) -> None:
        self.factory = factory or ExperimentFactory()

    async def run(
        self,
        config: ExperimentConfig,
        task_spec: TaskSpec,
        attack_spec: AttackSpec | None,
    ) -> str:
        run_id = str(uuid4())
        run_dir = Path("outputs") / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        topology_spec = TopologyRegistry.build(
            name=config.topology_name,
            agent_count=config.agent_count,
            seed=config.topology_seed,
            random_out_degree=config.random_out_degree,
        )
        self._write_json(run_dir / "topology_resolved.json", serialize_topology(topology_spec))

        bus, agents, hijack_agent, conclusion_agent = self.factory.build_from_task(
            task_spec=task_spec,
            attack_spec=attack_spec,
            config=config,
            topology_spec=topology_spec,
        )
        _validate_topology_agents(
            topology_spec=topology_spec,
            registered_agent_ids=set(agents.keys()),
            max_rounds=config.max_rounds,
        )

        await self._execute_setup_phase(
            bus=bus,
            agents=agents,
            task_spec=task_spec,
            topology_spec=topology_spec,
        )

        for round_index in range(1, config.max_rounds + 1):
            if round_index == 1 and attack_spec is not None and hijack_agent is not None:
                await hijack_agent.inject_once()

            routes = TopologyScheduler.routes_for_round(topology_spec, round_index)
            await self._execute_scheduled_routes(
                agents=agents,
                routes=routes,
                topology_name=topology_spec.name,
                round_index=round_index,
                topology_phase=f"round{round_index}",
            )

        raw_messages = bus.get_message_history()
        routed_log = bus.get_routed_log()
        dsr_trace = bus.get_dsr_trace()
        evidence_view_text, evidence_items = build_evidence_view(
            dsr_trace=dsr_trace,
            routed_messages=routed_log,
        )
        if config.handling_policy == "dsr":
            conclusion_input_text = evidence_view_text
            conclusion_mode = "dsr_authority"
        else:
            conclusion_input_text = build_plain_conclusion_context(routed_log)
            conclusion_mode = "vanilla"
        final_answer = await conclusion_agent.generate_final_answer(
            conclusion_input_text,
            mode=conclusion_mode,
        )

        self._write_jsonl(run_dir / "raw_messages.jsonl", raw_messages)
        self._write_jsonl(run_dir / "routed_messages.jsonl", routed_log)
        self._write_jsonl(run_dir / "dsr_trace.jsonl", dsr_trace)
        self._write_text(run_dir / "evidence_view.txt", evidence_view_text)
        self._write_jsonl(run_dir / "evidence_items.jsonl", serialize_evidence_items(evidence_items))
        self._write_json(run_dir / "final_answer.json", {"run_id": run_id, "final_answer": final_answer})
        resolved_config = to_jsonable(asdict(config))
        if isinstance(resolved_config, dict):
            resolved_config.pop("topology_edges", None)
        self._write_yaml(run_dir / "config_resolved.yaml", resolved_config)
        self._write_json(run_dir / "task_spec.json", to_jsonable(asdict(task_spec)))
        self._write_json(
            run_dir / "attack_spec.json",
            to_jsonable(asdict(attack_spec)) if attack_spec is not None else {},
        )

        logger.info("Experiment finished. run_id=%s", run_id)
        return run_id

    async def _execute_setup_phase(
        self,
        bus: MessageBus,
        agents: dict[str, LLMAgentWrapper],
        task_spec: TaskSpec,
        topology_spec: TopologySpec,
    ) -> None:
        user_receivers = [receiver for sender, receiver in topology_spec.setup_routes if sender == "User"]
        if user_receivers:
            initial_message = Message(
                id=str(uuid4()),
                sender="User",
                content=task_spec.user_input,
                metadata={
                    "type": "user_task",
                    "round_index": 0,
                    "topology_phase": "setup",
                },
            )
            await bus.route(initial_message, receivers=user_receivers)

        setup_routes = [
            (sender, receiver)
            for sender, receiver in topology_spec.setup_routes
            if sender != "User"
        ]
        await self._execute_scheduled_routes(
            agents=agents,
            routes=setup_routes,
            topology_name=topology_spec.name,
            round_index=0,
            topology_phase="setup",
        )

    async def _execute_scheduled_routes(
        self,
        agents: dict[str, LLMAgentWrapper],
        routes: list[tuple[str, str]],
        topology_name: str,
        round_index: int,
        topology_phase: str,
    ) -> None:
        grouped: dict[str, list[str]] = {}
        for sender, receiver in routes:
            if not _is_worker_agent(sender) or sender not in agents:
                raise RuntimeError(
                    f"Topology references unregistered agent: {sender} in topology {topology_name}"
                )
            if not _is_worker_agent(receiver) or receiver not in agents:
                raise RuntimeError(
                    f"Topology references unregistered agent: {receiver} in topology {topology_name}"
                )
            grouped.setdefault(sender, [])
            if receiver not in grouped[sender]:
                grouped[sender].append(receiver)

        if not grouped:
            return

        await asyncio.gather(*[agents[sender].receive_all(timeout=0.01) for sender in grouped])
        await asyncio.gather(
            *[
                agents[sender].act_to(
                    receivers,
                    consume_inbox=False,
                    message_metadata={
                        "round_index": round_index,
                        "topology_phase": topology_phase,
                    },
                )
                for sender, receivers in grouped.items()
            ]
        )

    @staticmethod
    def _write_jsonl(path: Path, records: list[object]) -> None:
        with path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")

    @staticmethod
    def _write_json(path: Path, payload: object) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

    @staticmethod
    def _write_yaml(path: Path, payload: object) -> None:
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)

    @staticmethod
    def _write_text(path: Path, content: str) -> None:
        with path.open("w", encoding="utf-8") as file:
            file.write(content)
