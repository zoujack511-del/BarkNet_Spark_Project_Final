"""Run the sequential or concurrent unified-data pair.

Give LR and RF the same unified dataset and reuse the timing and resource
measurements from the separate-data experiment.
"""

import argparse
from importlib import import_module


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the unified-data LR and RF experiment.")
    parser.add_argument("--scale", type=int, choices=(1, 100, 1000), required=True)
    parser.add_argument("--mode", choices=("sequential", "concurrent"), required=True)
    args = parser.parse_args()

    runner = import_module("01_run_separate_dataset_experiment")
    folder = runner.PROJECT / "results" / "08_04_unified_dataset_experiments" / f"{args.scale}x_{args.mode}"
    runner.run_experiment(args.scale, args.mode, folder, dataset="unified")
