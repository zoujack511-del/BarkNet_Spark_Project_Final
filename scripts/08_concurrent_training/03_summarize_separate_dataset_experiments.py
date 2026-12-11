"""Summarize the separate-data experiments.

Compare sequential and concurrent runs at both dataset scales and save the
measured values and percentage changes in one CSV file.
"""

import csv
import json
from pathlib import Path


def measurements(summary: dict) -> dict[str, float]:
    return {
        "lr_fit_seconds": summary["models"]["lr"]["fit_seconds"],
        "rf_fit_seconds": summary["models"]["rf"]["fit_seconds"],
        "overall_seconds": summary["overall_seconds"],
        "average_aggregate_cpu_percent": summary["average_aggregate_cpu_percent"],
        "peak_cluster_memory_mib": summary["peak_cluster_memory_mib"],
        "fit_overlap_seconds": summary["fit_overlap_seconds"],
    }


def summarize(root: Path, scales: tuple[int, ...]) -> None:
    rows = []
    for scale in scales:
        groups = []
        for mode in ("sequential", "concurrent"):
            path = root / f"{scale}x_{mode}" / "summary.json"
            groups.append(measurements(json.loads(path.read_text(encoding="utf-8"))))
        sequential, concurrent = groups
        for metric, before in sequential.items():
            after = concurrent[metric]
            change = 100 * (after / before - 1) if before else ""
            rows.append((scale, metric, before, after, change))

    output = root / "comparison.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("scale", "metric", "sequential", "concurrent", "change_percent"))
        writer.writerows(rows)
    print(f"Saved comparison: {output}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "results" / "08_01_separate_dataset_experiments"
    summarize(root, (1, 1000))
