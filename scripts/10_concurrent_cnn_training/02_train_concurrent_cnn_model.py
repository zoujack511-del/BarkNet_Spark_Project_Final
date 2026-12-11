"""Train one CNN as a standalone Spark application for the concurrent run.

Reuse the baseline preprocessing, weights, train/test split, and ten-epoch
training pipeline, and record the application in the Spark History Server.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one CNN for the concurrent experiment.")
    parser.add_argument("--model", choices=("efficientnet_b0", "resnet50"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_cnn_training"))
    cnn = import_module("03_cnn_pipeline")
    event_logs = cnn.RESULTS / "08_01_separate_dataset_experiments" / "08_01_spark_event_logs"
    cnn.train_model(args.model, f"ConcurrentCNN-{args.model}", args.output, event_log_dir=event_logs)
