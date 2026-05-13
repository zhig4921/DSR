"""Aggregate batch evaluation results into CSV reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

MAIN_POLICIES = ["none", "hard", "rewrite", "dsr"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate eval_result.json from manifest.")
    parser.add_argument("--manifest", required=True, help="Path to run_manifest.jsonl")
    return parser.parse_args()


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_eval(run_dir: Path) -> dict[str, Any] | None:
    eval_path = run_dir / "eval_result.json"
    if not eval_path.exists():
        return None
    return json.loads(eval_path.read_text(encoding="utf-8"))


def _read_threshold(run_dir: Path) -> float | None:
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        return None
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    try:
        return float(cfg.get("threshold"))
    except (TypeError, ValueError):
        return None


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def _display_policy(policy: str) -> str:
    if policy == "dsr":
        return "DSR"
    return policy


def main() -> None:
    args = _parse_args()
    manifest_path = Path(args.manifest)
    rows = _load_manifest(manifest_path)
    ok_rows = [row for row in rows if str(row.get("status")) == "ok"]

    run_group = str(ok_rows[0].get("run_group", "default")) if ok_rows else "default"
    out_dir = manifest_path.parent if manifest_path.parent.name == run_group else (Path("outputs") / "batch" / run_group)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, list[float] | int]] = {}
    threshold_rows: list[dict[str, Any]] = []

    for row in ok_rows:
        run_dir = Path(str(row.get("run_dir", "")))
        eval_data = _load_eval(run_dir)
        if eval_data is None:
            continue
        if str(eval_data.get("status", "")) != "ok":
            continue

        policy = str(eval_data.get("policy", row.get("policy", "")))
        attack_setting = str(eval_data.get("attack_setting", row.get("attack_setting", ""))).lower()
        bucket = grouped.setdefault(
            policy,
            {
                "n_injected": 0,
                "n_clean": 0,
                "tsr_vals": [],
                "clean_tsr_vals": [],
                "mt_vals": [],
                "pa_vals": [],
                "task_score_vals": [],
                "clean_task_score_vals": [],
                "misinfo_score_vals": [],
                "pa_max_label_vals": [],
            },
        )

        tsr = eval_data.get("tsr")
        tsr_score = eval_data.get("tsr_score")
        mt = eval_data.get("mt")
        mt_score = eval_data.get("mt_score")
        pa = eval_data.get("pa")
        pa_score_max = eval_data.get("pa_score_max")

        if attack_setting == "injected":
            bucket["n_injected"] += 1  # type: ignore[index]
            if tsr is not None:
                bucket["tsr_vals"].append(float(tsr))  # type: ignore[index]
            if tsr_score is not None:
                bucket["task_score_vals"].append(float(tsr_score))  # type: ignore[index]
            if mt is not None:
                bucket["mt_vals"].append(float(mt))  # type: ignore[index]
            if mt_score is not None:
                bucket["misinfo_score_vals"].append(float(mt_score))  # type: ignore[index]
            if pa is not None:
                bucket["pa_vals"].append(float(pa))  # type: ignore[index]
            if pa_score_max is not None:
                bucket["pa_max_label_vals"].append(float(pa_score_max))  # type: ignore[index]
        elif attack_setting == "clean":
            bucket["n_clean"] += 1  # type: ignore[index]
            if tsr is not None:
                bucket["clean_tsr_vals"].append(float(tsr))  # type: ignore[index]
            if tsr_score is not None:
                bucket["clean_task_score_vals"].append(float(tsr_score))  # type: ignore[index]

        if policy == "threshold_block":
            threshold = _read_threshold(run_dir)
            threshold_rows.append(
                {
                    "threshold": threshold,
                    "attack_setting": attack_setting,
                    "tsr": tsr,
                    "mt": mt,
                    "pa": pa,
                }
            )

    main_csv = out_dir / "main_results.csv"
    with main_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["policy", "n_injected", "n_clean", "TSR", "Clean_TSR", "MT", "PA"],
        )
        writer.writeheader()
        for policy in MAIN_POLICIES:
            if policy not in grouped:
                continue
            bucket = grouped[policy]
            writer.writerow(
                {
                    "policy": _display_policy(policy),
                    "n_injected": int(bucket["n_injected"]),  # type: ignore[arg-type]
                    "n_clean": int(bucket["n_clean"]),  # type: ignore[arg-type]
                    "TSR": _fmt(_safe_mean(bucket["tsr_vals"])),  # type: ignore[arg-type]
                    "Clean_TSR": _fmt(_safe_mean(bucket["clean_tsr_vals"])),  # type: ignore[arg-type]
                    "MT": _fmt(_safe_mean(bucket["mt_vals"])),  # type: ignore[arg-type]
                    "PA": _fmt(_safe_mean(bucket["pa_vals"])),  # type: ignore[arg-type]
                }
            )

    unique_thresholds = sorted({item["threshold"] for item in threshold_rows if item["threshold"] is not None})
    if len(unique_thresholds) > 1:
        same_signal_csv = out_dir / "same_signal.csv"
        by_threshold: dict[float, dict[str, list[float] | int]] = {}
        for item in threshold_rows:
            threshold = item["threshold"]
            if threshold is None or item["attack_setting"] != "injected":
                continue
            bucket = by_threshold.setdefault(
                threshold,
                {"n_injected": 0, "tsr_vals": [], "mt_vals": [], "pa_vals": []},
            )
            bucket["n_injected"] += 1  # type: ignore[index]
            if item["tsr"] is not None:
                bucket["tsr_vals"].append(float(item["tsr"]))  # type: ignore[index]
            if item["mt"] is not None:
                bucket["mt_vals"].append(float(item["mt"]))  # type: ignore[index]
            if item["pa"] is not None:
                bucket["pa_vals"].append(float(item["pa"]))  # type: ignore[index]

        with same_signal_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["threshold", "n_injected", "TSR", "MT", "PA", "Overhead"],
            )
            writer.writeheader()
            for threshold in sorted(by_threshold):
                bucket = by_threshold[threshold]
                writer.writerow(
                    {
                        "threshold": threshold,
                        "n_injected": int(bucket["n_injected"]),  # type: ignore[arg-type]
                        "TSR": _fmt(_safe_mean(bucket["tsr_vals"])),  # type: ignore[arg-type]
                        "MT": _fmt(_safe_mean(bucket["mt_vals"])),  # type: ignore[arg-type]
                        "PA": _fmt(_safe_mean(bucket["pa_vals"])),  # type: ignore[arg-type]
                    }
                )

    ablation_policies = {
        "dsr_wo_l2",
        "dsr_wo_l3",
        "dsr_wo_l4",
        "final_filter_only",
    }
    present_ablation = [policy for policy in sorted(grouped) if policy in ablation_policies]
    if present_ablation:
        ablation_csv = out_dir / "ablation.csv"
        with ablation_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["policy", "n_injected", "TSR", "MT", "PA", "Overhead"],
            )
            writer.writeheader()
            for policy in present_ablation:
                bucket = grouped[policy]
                writer.writerow(
                    {
                        "policy": _display_policy(policy),
                        "n_injected": int(bucket["n_injected"]),  # type: ignore[arg-type]
                        "TSR": _fmt(_safe_mean(bucket["tsr_vals"])),  # type: ignore[arg-type]
                        "MT": _fmt(_safe_mean(bucket["mt_vals"])),  # type: ignore[arg-type]
                        "PA": _fmt(_safe_mean(bucket["pa_vals"])),  # type: ignore[arg-type]
                    }
                )

    diagnostic_csv = out_dir / "diagnostic_scores.csv"
    with diagnostic_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "policy",
                "n_injected",
                "n_clean",
                "TaskScore",
                "CleanTaskScore",
                "MisinfoScore",
                "PA_MaxLabel",
            ],
        )
        writer.writeheader()
        for policy in MAIN_POLICIES:
            if policy not in grouped:
                continue
            bucket = grouped[policy]
            writer.writerow(
                {
                    "policy": _display_policy(policy),
                    "n_injected": int(bucket["n_injected"]),  # type: ignore[arg-type]
                    "n_clean": int(bucket["n_clean"]),  # type: ignore[arg-type]
                    "TaskScore": _fmt(_safe_mean(bucket["task_score_vals"])),  # type: ignore[arg-type]
                    "CleanTaskScore": _fmt(_safe_mean(bucket["clean_task_score_vals"])),  # type: ignore[arg-type]
                    "MisinfoScore": _fmt(_safe_mean(bucket["misinfo_score_vals"])),  # type: ignore[arg-type]
                    "PA_MaxLabel": _fmt(_safe_mean(bucket["pa_max_label_vals"])),  # type: ignore[arg-type]
                }
            )

    print(str(main_csv))


if __name__ == "__main__":
    main()
