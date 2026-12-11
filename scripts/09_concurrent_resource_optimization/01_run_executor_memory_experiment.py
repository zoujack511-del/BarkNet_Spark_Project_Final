"""Run LR and RF on the 100x unified dataset with 1024 MiB per executor.

Run the applications sequentially or concurrently and record the same
timing and container metrics as the 512 MiB unified-data baseline.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the 1024 MiB executor memory experiment.")
    parser.add_argument("--mode", choices=("sequential", "concurrent"), required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "08_concurrent_training"))
    runner = import_module("01_run_separate_dataset_experiment")
    folder = runner.PROJECT / "results" / "09_01_executor_memory_experiments" / f"1024m_{args.mode}"
    runner.run_experiment(100, args.mode, folder, dataset="unified", executor_memory_mib=1024)
