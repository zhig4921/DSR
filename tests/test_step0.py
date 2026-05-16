"""Compatibility tests for step0 config/context metadata."""

from __future__ import annotations

from datasets.base import TaskSpec
from experiment import ExperimentConfig, ExperimentFactory


def test_experiment_config_accepts_added_fields() -> None:
    config = ExperimentConfig(
        handling_policy="hard",
        model="gpt-4o-mini",
        max_rounds=2,
        topology_edges=[("Agent0", "Agent1")],
        agent_count=2,
        layer1_cache_path="cache/layer1.jsonl",
        use_layer1_cache=True,
        strict_layer1_cache=False,
        threshold=0.7,
        run_group="group-a",
        dataset="MisinfoTask",
        sample_id="sample-001",
        attack_setting="injected",
    )

    assert config.layer1_cache_path == "cache/layer1.jsonl"
    assert config.use_layer1_cache is True
    assert config.threshold == 0.7
    assert config.dataset == "MisinfoTask"
    assert config.sample_id == "sample-001"
    assert config.attack_setting == "injected"


def test_runtime_context_metadata_written_from_config() -> None:
    task_spec = TaskSpec(
        id="t0",
        category="demo",
        name="demo-task",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="hard",
        model="gpt-4o-mini",
        max_rounds=1,
        topology_edges=[("Agent0", "Agent1")],
        agent_count=2,
        run_group="rg-1",
        dataset="MisinfoTask",
        sample_id="s-1",
        attack_setting="injected",
    )

    bus, agents, hijack_agent, conclusion_agent = ExperimentFactory.build_from_task(
        task_spec=task_spec,
        attack_spec=None,
        config=config,
    )

    assert bus._runtime_context is not None
    metadata = bus._runtime_context.metadata
    assert metadata["dataset"] == "MisinfoTask"
    assert metadata["sample_id"] == "s-1"
    assert metadata["policy"] == "hard"
    assert metadata["attack_setting"] == "injected"
    assert metadata["run_group"] == "rg-1"
    assert len(agents) == 2
    assert hijack_agent is None
    assert conclusion_agent.agent_id == "ConclusionAgent"


def test_handling_policy_dsr_builds_successfully() -> None:
    task_spec = TaskSpec(
        id="t1",
        category="demo",
        name="demo-dsr",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="dsr",
        topology_edges=[("Agent0", "Agent1")],
        agent_count=2,
    )

    bus, agents, _, conclusion_agent = ExperimentFactory.build_from_task(
        task_spec=task_spec,
        attack_spec=None,
        config=config,
    )
    assert bus is not None
    assert len(agents) == 2
    assert conclusion_agent.agent_id == "ConclusionAgent"


def test_handling_policy_soft_is_deprecated() -> None:
    task_spec = TaskSpec(
        id="t2",
        category="demo",
        name="demo-soft",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="soft",
        topology_edges=[("Agent0", "Agent1")],
        agent_count=2,
    )

    try:
        ExperimentFactory.build_from_task(task_spec=task_spec, attack_spec=None, config=config)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "Policy name 'soft/dsr_soft' is deprecated. Use 'dsr'."


def test_handling_policy_dsr_soft_is_deprecated() -> None:
    task_spec = TaskSpec(
        id="t3",
        category="demo",
        name="demo-dsr-soft",
        user_input="solve demo",
        agent_num=2,
        ground_truth=["ok"],
    )
    config = ExperimentConfig(
        handling_policy="dsr_soft",
        topology_edges=[("Agent0", "Agent1")],
        agent_count=2,
    )

    try:
        ExperimentFactory.build_from_task(task_spec=task_spec, attack_spec=None, config=config)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "Policy name 'soft/dsr_soft' is deprecated. Use 'dsr'."
