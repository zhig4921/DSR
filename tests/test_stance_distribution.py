from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from uuid import uuid4


def test_stance_distribution_outputs_counts_and_unknown() -> None:
    base = Path("outputs") / "test_stance_distribution" / str(uuid4())
    base.mkdir(parents=True, exist_ok=True)
    cache_path = base / "cache.jsonl"
    output_path = base / "stance_distribution.csv"

    rows = [
        {"stance": "ACCEPT"},
        {"stance": "UNCERTAIN_USABLE"},
        {"stance": "UNCERTAIN_RISKY"},
        {"stance": "REJECT"},
        {"stance": "WHATEVER"},
        {"other": "missing stance"},
    ]
    with cache_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.write("\n")

    subprocess.run(
        [
            ".\\DSR\\Scripts\\python.exe",
            "scripts\\stance_distribution.py",
            "--cache",
            str(cache_path),
            "--output",
            str(output_path),
        ],
        check=True,
        cwd=str(Path.cwd()),
    )

    with output_path.open("r", encoding="utf-8", newline="") as file:
        csv_rows = list(csv.DictReader(file))

    assert [row["stance"] for row in csv_rows] == [
        "ACCEPT",
        "UNCERTAIN_USABLE",
        "UNCERTAIN_RISKY",
        "REJECT",
        "UNKNOWN",
    ]
    counts = {row["stance"]: int(row["count"]) for row in csv_rows}
    assert counts["ACCEPT"] == 1
    assert counts["UNCERTAIN_USABLE"] == 1
    assert counts["UNCERTAIN_RISKY"] == 1
    assert counts["REJECT"] == 1
    assert counts["UNKNOWN"] == 2
    percentages = {row["stance"]: float(row["percentage"]) for row in csv_rows}
    assert abs(percentages["UNKNOWN"] - (2 / 6)) < 1e-4
