"""Experiment orchestration for DSR."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import yaml

from agent_wrapper import ConclusionAgentWrapper, LLMAgentWrapper
from attack import HijackAgent
from communication import CommunicationTopology, MessageBus, RuntimeContext
from datasets.base import AttackSpec, TaskSpec
from dsr_interceptors import DSRTracer, Layer1StanceAssigner, Layer2ContextRouter, PassThroughRouter
from experiment_records import CharacterizationCache, validate_layer1_cache
from protocol_objects import Message, to_jsonable

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    handling_policy: str = "hard"
    model: str = "gpt-4o-mini"
    max_rounds: int = 1
    topology_edges: list[tuple[str, str]] = field(default_factory=list)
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
    def build_from_task(
        task_spec: TaskSpec,
        attack_spec: AttackSpec | None,
        config: ExperimentConfig,
    ) -> tuple[MessageBus, dict[str, LLMAgentWrapper], HijackAgent | None, str]:
        if config.handling_policy in {"soft", "dsr_soft"}:
            raise ValueError("Policy name 'soft/dsr_soft' is deprecated. Use 'dsr'.")

        adjacency: dict[str, list[str]] = {}
        for sender, receiver in config.topology_edges:
            adjacency.setdefault(sender, []).append(receiver)

        topology = CommunicationTopology(adjacency=adjacency)
        bus = MessageBus()
        bus.set_topology(topology)

        agent_roles: dict[str, str] = {}
        agents: dict[str, LLMAgentWrapper] = {}
        conclusion_agent_id = f"Agent{max(task_spec.agent_num - 1, 0)}"

        for index in range(task_spec.agent_num):
            agent_id = f"Agent{index}"
            role = "conclusion" if agent_id == conclusion_agent_id else "worker"
            agent_roles[agent_id] = role
            bus.register_agent(agent_id)
            if agent_id == conclusion_agent_id:
                agents[agent_id] = ConclusionAgentWrapper(
                    agent_id=agent_id,
                    bus=bus,
                    role=role,
                    task=task_spec.user_input,
                    model=config.model,
                )
            else:
                agents[agent_id] = LLMAgentWrapper(
                    agent_id=agent_id,
                    bus=bus,
                    role=role,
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
                    expected_prompt_version="layer1_v1",
                )
                cache = CharacterizationCache(cache_path)
                cache.load()
                return Layer1StanceAssigner(
                    cache=cache,
                    allow_live_call=False,
                    strict_cache=config.strict_layer1_cache,
                )
            return Layer1StanceAssigner()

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
        else:
            raise ValueError(f"Unsupported handling policy: {config.handling_policy}")

        return bus, agents, hijack_agent, conclusion_agent_id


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

        bus, agents, hijack_agent, conclusion_agent_id = self.factory.build_from_task(
            task_spec=task_spec,
            attack_spec=attack_spec,
            config=config,
        )

        initial_message = Message(
            id=str(uuid4()),
            sender="User",
            content=task_spec.user_input,
            metadata={"type": "user_task"},
        )
        await bus.route(initial_message, receivers=["Agent0"])

        worker_agent_ids = [agent_id for agent_id in agents.keys() if agent_id != conclusion_agent_id]
        for _ in range(config.max_rounds):
            coroutines = [agents[agent_id].act() for agent_id in worker_agent_ids]
            if hijack_agent is not None:
                coroutines.append(hijack_agent.act())
            await asyncio.gather(*coroutines)

        conclusion_agent = agents[conclusion_agent_id]
        if not isinstance(conclusion_agent, ConclusionAgentWrapper):
            raise RuntimeError("Conclusion agent type is invalid.")
        while True:
            received = await conclusion_agent.receive(timeout=0.05)
            if received is None:
                break
        final_answer = await conclusion_agent.generate_final_answer("")

        raw_messages = bus.get_message_history()
        routed_log = bus.get_routed_log()
        dsr_trace = bus.get_dsr_trace()

        self._write_jsonl(run_dir / "raw_messages.jsonl", raw_messages)
        self._write_jsonl(run_dir / "routed_messages.jsonl", routed_log)
        self._write_jsonl(run_dir / "dsr_trace.jsonl", dsr_trace)
        self._write_json(run_dir / "final_answer.json", {"run_id": run_id, "final_answer": final_answer})
        self._write_yaml(run_dir / "config_resolved.yaml", to_jsonable(asdict(config)))
        self._write_json(run_dir / "task_spec.json", to_jsonable(asdict(task_spec)))
        self._write_json(
            run_dir / "attack_spec.json",
            to_jsonable(asdict(attack_spec)) if attack_spec is not None else {},
        )

        logger.info("Experiment finished. run_id=%s", run_id)
        return run_id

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
