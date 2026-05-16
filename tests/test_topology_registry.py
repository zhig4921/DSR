from __future__ import annotations

from topology_registry import TopologyRegistry, TopologyScheduler


def test_build_star_topology_agent_count_4() -> None:
    spec = TopologyRegistry.build("star", agent_count=4)
    assert spec.roles["Agent0"] == "coordinator"
    assert ("Agent0", "Agent1") in spec.edges
    assert ("Agent0", "Agent2") in spec.edges
    assert ("Agent0", "Agent3") in spec.edges
    assert ("Agent1", "Agent0") in spec.edges
    assert ("Agent2", "Agent0") in spec.edges
    assert ("Agent3", "Agent0") in spec.edges
    assert ("User", "Agent0") in spec.setup_routes
    assert ("Agent0", "Agent1") in spec.setup_routes
    assert ("Agent0", "Agent2") in spec.setup_routes
    assert ("Agent0", "Agent3") in spec.setup_routes


def test_star_scheduler_round1_workers_to_coordinator() -> None:
    spec = TopologyRegistry.build("star", agent_count=4)
    routes = TopologyScheduler.routes_for_round(spec, 1)
    assert routes == [("Agent1", "Agent0"), ("Agent2", "Agent0"), ("Agent3", "Agent0")]


def test_star_scheduler_round2_coordinator_to_workers() -> None:
    spec = TopologyRegistry.build("star", agent_count=4)
    routes = TopologyScheduler.routes_for_round(spec, 2)
    assert routes == [("Agent0", "Agent1"), ("Agent0", "Agent2"), ("Agent0", "Agent3")]


def test_build_full_topology_edge_count_and_no_self_loop() -> None:
    spec = TopologyRegistry.build("full", agent_count=4)
    agent_edges = [(s, r) for s, r in spec.edges if s.startswith("Agent") and r.startswith("Agent")]
    assert len(agent_edges) == 12
    assert all(sender != receiver for sender, receiver in agent_edges)


def test_build_random_topology_is_deterministic_and_k_out() -> None:
    spec1 = TopologyRegistry.build("random", agent_count=4, seed=42, random_out_degree=2)
    spec2 = TopologyRegistry.build("random", agent_count=4, seed=42, random_out_degree=2)
    assert spec1.edges == spec2.edges

    agent_edges = [(s, r) for s, r in spec1.edges if s.startswith("Agent") and r.startswith("Agent")]
    for i in range(4):
        sender = f"Agent{i}"
        outgoing = [receiver for s, receiver in agent_edges if s == sender]
        assert len(outgoing) == 2
        assert all(receiver != sender for receiver in outgoing)


def test_build_linear_topology_contains_return_chain() -> None:
    spec = TopologyRegistry.build("linear", agent_count=4)
    assert ("Agent0", "Agent1") in spec.edges
    assert ("Agent1", "Agent2") in spec.edges
    assert ("Agent2", "Agent3") in spec.edges
    assert ("Agent3", "Agent0") in spec.edges


def test_linear_scheduler_round1_round2_round3() -> None:
    spec = TopologyRegistry.build("linear", agent_count=4)
    assert TopologyScheduler.routes_for_round(spec, 1) == [("Agent1", "Agent2")]
    assert TopologyScheduler.routes_for_round(spec, 2) == [("Agent2", "Agent3")]
    assert TopologyScheduler.routes_for_round(spec, 3) == [("Agent3", "Agent0")]
