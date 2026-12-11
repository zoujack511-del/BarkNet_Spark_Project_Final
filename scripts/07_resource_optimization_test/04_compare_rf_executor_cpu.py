"""
Keep the 1000x training data, model parameters, and 1024 MiB executor memory
fixed. Choose one or two cores per executor and record the fitting time.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path


EXECUTOR_MEMORY_MIB = 1024


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one four-core Random Forest CPU trial.")
    parser.add_argument("--cores-per-executor", type=int, choices=(1, 2), required=True)
    parser.add_argument("--trial", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    pipeline = import_module("04_mllib_pipeline")
    forest = import_module("03_train_random_forest")
    trials = pipeline.RESULTS / "07_04_rf_executor_cpu"
    trials.mkdir(exist_ok=True)
    cores = args.cores_per_executor
    executors = 4 // cores
    run_name = f"{EXECUTOR_MEMORY_MIB}m_{executors}x{cores}_trial_{args.trial:02d}"

    pipeline.train_pipeline(
        f"RFCPU-{run_name}",
        forest.make_random_forest_pipeline,
        trials / run_name,
        dataset_path=pipeline.RESULTS / "07_01_mllib_dataset_1000x",
        replication_factor=1000,
        executor_memory_mib=EXECUTOR_MEMORY_MIB,
        executor_cores=cores,
        total_executor_cores=4,
        save_model=False,
    )


if __name__ == "__main__":
    main()
