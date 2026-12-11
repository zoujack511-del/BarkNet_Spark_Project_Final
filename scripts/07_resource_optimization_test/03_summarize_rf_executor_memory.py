"""Summarize the three Random Forest memory groups for PDF Table 5.

Read three trials for each executor memory setting and save the recorded fit
times, arithmetic means, and sample standard deviations as a CSV table.
"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory


def main() -> None:
    results = Path(__file__).resolve().parents[2] / "results"
    trials = results / "07_02_rf_executor_memory"
    rows = []

    for memory in (512, 1024, 1536):
        times = []
        for trial in (1, 2, 3):
            path = trials / f"{memory}m_trial_{trial:02d}" / "metrics.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            if (run["executor_memory_mib"], run["training_rows"], run["test_rows"]) != (
                memory, 2_581_000, 739
            ):
                raise SystemExit(f"Unexpected trial configuration in {path}")
            times.append(run["fit_seconds"])

        average, deviation = mean(times), stdev(times)
        rows.append((memory, *times, average, deviation))
        print(f"{memory} MiB: mean {average:.2f} s, sample SD {deviation:.2f} s")

    output = results / "07_03_rf_executor_memory_summary.csv"
    with TemporaryDirectory(dir=results) as temp_dir:
        staged = Path(temp_dir) / output.name
        with staged.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow((
                "executor_memory_mib", "trial_1_seconds", "trial_2_seconds", "trial_3_seconds",
                "mean_seconds", "sample_std_seconds",
            ))
            writer.writerows(rows)
        staged.replace(output)
    print(f"Saved memory comparison: {output}")


if __name__ == "__main__":
    main()
