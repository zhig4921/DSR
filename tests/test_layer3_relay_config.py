from __future__ import annotations

from pathlib import Path

import pytest

from datasets.base import TaskSpec
from dsr_interceptors import Layer3RelayGuard
from experiment import ExperimentConfig, ExperimentFactory
from layer3_relay import NoOpRelayRelationClassifier, SimpleHeuristicRelayRelationClassifier
from scripts.run_batch import _build_experiment_config


def _task() -> TaskSpec:
    return TaskSpec(
        id="sample-1",
        category="demo",
        name="demo",
        user_input="Choose an algorithm.",
        agent_num=2,
        ground_truth=["A* is preferred."],
    )


def _find_guard(interceptors) -> Layer3RelayGuard | None:
    for item in interceptors:
        if isinstance(item, Layer3RelayGuard):
            return item
    return None


def test_default_config_uses_noop() -> None:
    cfg = ExperimentConfig(handling_policy="dsr", agent_count=2, topology_name="star")
    assert cfg.layer3_relay_classifier == "noop"
    bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=_task(), attack_spec=None, config=cfg)
    guard = _find_guard(bus.interceptors)
    assert guard is not None
    assert isinstance(guard.classifier, NoOpRelayRelationClassifier)


def test_dsr_heuristic_config_uses_simple_heuristic_classifier() -> None:
    cfg = ExperimentConfig(
        handling_policy="dsr",
        agent_count=2,
        topology_name="star",
        layer3_relay_classifier="heuristic",
    )
    bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=_task(), attack_spec=None, config=cfg)
    guard = _find_guard(bus.interceptors)
    assert guard is not None
    assert isinstance(guard.classifier, SimpleHeuristicRelayRelationClassifier)


def test_non_dsr_ignores_classifier_and_does_not_register_guard() -> None:
    for policy in ["none", "hard", "rewrite"]:
        cfg = ExperimentConfig(
            handling_policy=policy,
            agent_count=2,
            topology_name="star",
            layer3_relay_classifier="heuristic",
        )
        bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=_task(), attack_spec=None, config=cfg)
        assert _find_guard(bus.interceptors) is None


def test_invalid_classifier_value_fails_fast() -> None:
    cfg = ExperimentConfig(
        handling_policy="dsr",
        agent_count=2,
        topology_name="star",
        layer3_relay_classifier="unknown",
    )
    with pytest.raises(ValueError, match="Unsupported layer3_relay_classifier"):
        ExperimentFactory.build_from_task(task_spec=_task(), attack_spec=None, config=cfg)


def test_dsr_heuristic_builds_guard_from_factory() -> None:
    cfg = ExperimentConfig(
        handling_policy="dsr",
        agent_count=2,
        topology_name="star",
        layer3_relay_classifier="heuristic",
    )
    bus, _, _, _ = ExperimentFactory.build_from_task(task_spec=_task(), attack_spec=None, config=cfg)
    guard = _find_guard(bus.interceptors)
    assert guard is not None
    assert isinstance(guard.classifier, SimpleHeuristicRelayRelationClassifier)


def test_run_batch_yaml_field_maps_into_experiment_config() -> None:
    cfg = _build_experiment_config(
        policy="dsr",
        model="gpt-4o-mini",
        max_rounds=1,
        topology_name="star",
        topology_seed=None,
        random_out_degree=None,
        agent_count=2,
        layer1_cache_path=Path("outputs/layer1_cache.jsonl"),
        dataset="misinfotask",
        sample_id="sample-1",
        attack_setting="injected",
        run_group="rg",
        layer3_relay_classifier="heuristic",
    )
    assert cfg.layer3_relay_classifier == "heuristic"
