"""Train one model for the sequential and concurrent MLlib experiments.

Use the assigned A/B subset in the separate-data experiment and all records
in the unified experiment. Use one or two single-core executors with the
requested memory and write event logs for the History Server.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one model in its own Spark application.")
    parser.add_argument("--model", choices=("lr", "rf"), required=True)
    parser.add_argument("--scale", type=int, choices=(1, 100, 1000), required=True)
    parser.add_argument("--dataset", choices=("separate", "unified"), default="separate")
    parser.add_argument("--executors", type=int, choices=(1, 2), default=1)
    parser.add_argument("--executor-memory-mib", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    shared = import_module("04_mllib_pipeline")
    if args.model == "lr":
        make_pipeline = import_module("02_train_logistic_regression").make_logistic_pipeline
    else:
        make_pipeline = import_module("03_train_random_forest").make_random_forest_pipeline

    subset = {"lr": "A", "rf": "B"}[args.model] if args.dataset == "separate" else None
    dataset = shared.DATASET if args.scale == 1 else shared.RESULTS / f"07_01_mllib_dataset_{args.scale}x"
    event_logs = shared.RESULTS / "08_01_separate_dataset_experiments" / "08_01_spark_event_logs"
    shared.train_pipeline(
        f"{args.dataset.capitalize()}-{args.output.parent.name}-{args.model}-{subset or 'all'}",
        make_pipeline,
        args.output,
        dataset_path=dataset,
        replication_factor=args.scale,
        executor_memory_mib=args.executor_memory_mib,
        total_executor_cores=args.executors,
        subset=subset,
        event_log_dir=event_logs,
        save_model=False,
    )


if __name__ == "__main__":
    main()
