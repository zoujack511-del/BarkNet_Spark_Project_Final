"""Compare the 512 and 1024 MiB runs on the 100x unified dataset.

Verify the model inputs and results, then save sequential and concurrent
timings, resource use, and speedup for the executor memory experiment.
"""

import csv
import json
import sys
from importlib import import_module
from pathlib import Path
from statistics import mean


SCRIPTS = Path(__file__).resolve().parents[1]
RESULTS = SCRIPTS.parent / "results"
BASELINE = RESULTS / "08_04_unified_dataset_experiments"
OUTPUT = RESULTS / "09_01_executor_memory_experiments"


def mean_memory(folder: Path, summary: dict) -> float:
    if "mean_cluster_memory_mib" in summary:
        return summary["mean_cluster_memory_mib"]

    sys.path.insert(0, str(SCRIPTS / "08_concurrent_training"))
    runner = import_module("01_run_separate_dataset_experiment")
    attempts = runner.history_attempts({model["spark_application_id"] for model in summary["models"].values()})
    windows = [(row["startTimeEpoch"] / 1000, row["endTimeEpoch"] / 1000) for row in attempts.values()]
    with (folder / "resources.csv").open(encoding="utf-8", newline="") as file:
        samples = [
            float(row["cluster_memory_mib"]) for row in csv.DictReader(file)
            if any(start <= float(row["epoch"]) <= end for start, end in windows)
        ]
    if len(samples) != summary["resource_samples"] or not samples:
        raise SystemExit(f"Resource sample count differs from the saved summary: {folder}")
    return mean(samples)


def main() -> None:
    results = {}
    predictions = {}
    for memory, root, prefix in ((512, BASELINE, "100x"), (1024, OUTPUT, "1024m")):
        runs = {}
        for mode in ("sequential", "concurrent"):
            folder = root / f"{prefix}_{mode}"
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if (summary["dataset"], summary["scale"], summary["mode"]) != ("unified", 100, mode):
                raise SystemExit(f"Unexpected run settings: {folder}")
            runs[mode] = summary
            for name in ("lr", "rf"):
                model = json.loads((folder / name / "metrics.json").read_text(encoding="utf-8"))
                config = tuple(model[key] for key in (
                    "training_rows", "test_rows", "executor_memory_mib", "executor_cores", "total_executor_cores",
                ))
                if config != (258100, 739, memory, 1, 1):
                    raise SystemExit(f"Unexpected model configuration: {folder / name}")
                scores = (model["accuracy"], model["macro_f1"], model["confusion_matrix"])
                if predictions.setdefault(name, scores) != scores:
                    print(f"Test results differ from the 512 MiB sequential baseline: {folder / name}")

        sequence = runs["sequential"]["overall_seconds"]
        concurrent = runs["concurrent"]
        duration = concurrent["overall_seconds"]
        results[memory] = {
            "concurrent_lr_fit_seconds": concurrent["models"]["lr"]["fit_seconds"],
            "concurrent_rf_fit_seconds": concurrent["models"]["rf"]["fit_seconds"],
            "sequential_overall_seconds": sequence,
            "concurrent_overall_seconds": duration,
            "concurrent_fit_overlap_seconds": concurrent["fit_overlap_seconds"],
            "concurrent_average_cpu_percent": concurrent["average_aggregate_cpu_percent"],
            "concurrent_mean_memory_mib": mean_memory(root / f"{prefix}_concurrent", concurrent),
            "concurrent_peak_memory_mib": concurrent["peak_cluster_memory_mib"],
            "speedup": sequence / duration,
            "time_reduction_percent": 100 * (1 - duration / sequence),
        }

    comparison = OUTPUT / "comparison.csv"
    with comparison.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("metric", "512_mib", "1024_mib"))
        for metric, baseline in results[512].items():
            writer.writerow((metric, baseline, results[1024][metric]))
    print(f"Saved memory comparison: {comparison}")


if __name__ == "__main__":
    main()
