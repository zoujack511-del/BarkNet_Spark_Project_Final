"""Run one Random Forest executor memory trial.

Fit the baseline forest on the 1000x training dataset with the selected
executor memory. Keep the CPU allocation, model settings, and test set fixed.
Save the fit time and evaluation metrics for this trial.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Random Forest executor memory trial.")
    parser.add_argument("--executor-memory-mib", type=int, choices=(512, 1024, 1536), required=True)
    parser.add_argument("--trial", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    pipeline = import_module("04_mllib_pipeline")
    forest = import_module("03_train_random_forest")
    trials = pipeline.RESULTS / "07_02_rf_executor_memory"
    trials.mkdir(exist_ok=True)
    run_name = f"{args.executor_memory_mib}m_trial_{args.trial:02d}"

    pipeline.train_pipeline(
        f"RFMemory-{run_name}",
        forest.make_random_forest_pipeline,
        trials / run_name,
        dataset_path=pipeline.RESULTS / "07_01_mllib_dataset_1000x",
        replication_factor=1000,
        executor_memory_mib=args.executor_memory_mib,
        save_model=False,
    )


if __name__ == "__main__":
    main()
