"""Train one Random Forest in Spark Local Mode on this container's data.

Select the Parquet partition named for this container. Fit and evaluate
with the baseline RF settings, and write metrics and a Spark event log.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path
from socket import gethostname


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one node-local Random Forest.")
    parser.add_argument("--scale", type=int, choices=(1, 100), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prepared = import_module("07_prepare_node_local_mllib_datasets")
    node = gethostname()
    if (node, "train") not in prepared.EXPECTED_COUNTS:
        raise SystemExit(f"Unknown Spark node: {node}")
    counts = (prepared.EXPECTED_COUNTS[node, "train"], prepared.EXPECTED_COUNTS[node, "test"])

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    rf = import_module("03_train_random_forest")
    event_logs = prepared.RESULTS / "08_01_separate_dataset_experiments" / "08_01_spark_event_logs"
    rf.mllib_pipeline.train_pipeline(
        f"NodeLocal-{args.output.parent.name}-{node}-RF",
        rf.make_random_forest_pipeline,
        args.output,
        dataset_path=prepared.OUTPUT_PATH / f"source_node={node}",
        local_mode=True,
        expected_counts=counts,
        replication_factor=args.scale,
        event_log_dir=event_logs,
        save_model=False,
    )


if __name__ == "__main__":
    main()
