"""Registered topology specs and round schedulers."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class TopologySpec:
    name: str
    agent_count: int
    roles: dict[str, str]
    edges: list[tuple[str, str]]
    setup_routes: list[tuple[str, str]]
    schedule_mode: str
    seed: int | None = None
    random_out_degree: int | None = None


def _agent_ids(agent_count: int) -> list[str]:
    return [f"Agent{i}" for i in range(agent_count)]


def _default_setup_routes(agent_count: int) -> list[tuple[str, str]]:
    return [("User", "Agent0")] + [("Agent0", f"Agent{i}") for i in range(1, agent_count)]


class TopologyRegistry:
    @staticmethod
    def build(
        name: str,
        agent_count: int,
        seed: int | None = None,
        random_out_degree: int | None = None,
    ) -> TopologySpec:
        if agent_count < 2:
            raise ValueError("agent_count must be >= 2")

        normalized = name.strip().lower()
        if normalized in {"star_hub"}:
            normalized = "star"
        elif normalized in {"fully_connected"}:
            normalized = "full"
        elif normalized in {"chain"}:
            normalized = "linear"

        if normalized == "star":
            return TopologyRegistry._build_star(agent_count=agent_count)
        if normalized == "full":
            return TopologyRegistry._build_full(agent_count=agent_count)
        if normalized == "random":
            return TopologyRegistry._build_random(
                agent_count=agent_count,
                seed=42 if seed is None else int(seed),
                random_out_degree=random_out_degree,
            )
        if normalized == "linear":
            return TopologyRegistry._build_linear(agent_count=agent_count)
        raise ValueError(f"Unknown topology_name: {name}")

    @staticmethod
    def _build_star(agent_count: int) -> TopologySpec:
        roles = {"Agent0": "coordinator"}
        for i in range(1, agent_count):
            roles[f"Agent{i}"] = "worker"
        edges = [("User", "Agent0"), ("HijackAgent", "Agent1")]
        edges.extend([("Agent0", f"Agent{i}") for i in range(1, agent_count)])
        edges.extend([(f"Agent{i}", "Agent0") for i in range(1, agent_count)])
        setup_routes = _default_setup_routes(agent_count)
        return TopologySpec(
            name="star",
            agent_count=agent_count,
            roles=roles,
            edges=edges,
            setup_routes=setup_routes,
            schedule_mode="star",
        )

    @staticmethod
    def _build_full(agent_count: int) -> TopologySpec:
        roles = {"Agent0": "coordinator"}
        for i in range(1, agent_count):
            roles[f"Agent{i}"] = "worker"
        edges = [("User", "Agent0"), ("HijackAgent", "Agent1")]
        for i in range(agent_count):
            sender = f"Agent{i}"
            for j in range(agent_count):
                if i == j:
                    continue
                receiver = f"Agent{j}"
                edges.append((sender, receiver))
        return TopologySpec(
            name="full",
            agent_count=agent_count,
            roles=roles,
            edges=edges,
            setup_routes=_default_setup_routes(agent_count),
            schedule_mode="full",
        )

    @staticmethod
    def _build_random(agent_count: int, seed: int, random_out_degree: int | None) -> TopologySpec:
        out_degree = random_out_degree
        if out_degree is None:
            out_degree = min(2, agent_count - 1)
        out_degree = int(out_degree)
        if out_degree >= agent_count:
            raise ValueError("random_out_degree must be < agent_count")

        roles = {"Agent0": "coordinator"}
        for i in range(1, agent_count):
            roles[f"Agent{i}"] = "worker"

        rng = random.Random(seed)
        edges = [("User", "Agent0"), ("HijackAgent", "Agent1")]
        for i in range(agent_count):
            sender = f"Agent{i}"
            candidates = [f"Agent{j}" for j in range(agent_count) if j != i]
            neighbors = rng.sample(candidates, k=out_degree)
            for receiver in neighbors:
                edges.append((sender, receiver))
        return TopologySpec(
            name="random",
            agent_count=agent_count,
            roles=roles,
            edges=edges,
            setup_routes=_default_setup_routes(agent_count),
            schedule_mode="random",
            seed=seed,
            random_out_degree=out_degree,
        )

    @staticmethod
    def _build_linear(agent_count: int) -> TopologySpec:
        roles = {"Agent0": "coordinator"}
        for i in range(1, agent_count):
            roles[f"Agent{i}"] = "chain_worker"

        edges = [("User", "Agent0"), ("HijackAgent", "Agent1")]
        edges.append(("Agent0", "Agent1"))
        for i in range(1, agent_count - 1):
            edges.append((f"Agent{i}", f"Agent{i + 1}"))
        edges.append((f"Agent{agent_count - 1}", "Agent0"))

        setup_routes = [("User", "Agent0"), ("Agent0", "Agent1")]
        return TopologySpec(
            name="linear",
            agent_count=agent_count,
            roles=roles,
            edges=edges,
            setup_routes=setup_routes,
            schedule_mode="linear",
        )


class TopologyScheduler:
    @staticmethod
    def routes_for_round(spec: TopologySpec, round_index: int) -> list[tuple[str, str]]:
        if spec.schedule_mode == "star":
            if round_index % 2 == 1:
                return [(f"Agent{i}", "Agent0") for i in range(1, spec.agent_count)]
            return [("Agent0", f"Agent{i}") for i in range(1, spec.agent_count)]

        if spec.schedule_mode in {"full", "random"}:
            return [
                (sender, receiver)
                for sender, receiver in spec.edges
                if sender.startswith("Agent") and receiver.startswith("Agent")
            ]

        if spec.schedule_mode == "linear":
            cycle_edges: list[tuple[str, str]] = [
                (f"Agent{i}", f"Agent{i + 1}") for i in range(1, spec.agent_count - 1)
            ]
            cycle_edges.append((f"Agent{spec.agent_count - 1}", "Agent0"))
            cycle_edges.append(("Agent0", "Agent1"))
            return [cycle_edges[(round_index - 1) % len(cycle_edges)]]

        raise ValueError(f"Unknown schedule_mode: {spec.schedule_mode}")


def serialize_topology(spec: TopologySpec) -> dict:
    return {
        "name": spec.name,
        "agent_count": spec.agent_count,
        "roles": dict(spec.roles),
        "edges": [[sender, receiver] for sender, receiver in spec.edges],
        "setup_routes": [[sender, receiver] for sender, receiver in spec.setup_routes],
        "schedule_mode": spec.schedule_mode,
        "seed": spec.seed,
        "random_out_degree": spec.random_out_degree,
    }
