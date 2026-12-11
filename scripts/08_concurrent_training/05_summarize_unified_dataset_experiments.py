"""Summarize the unified-data experiments at three scales for PDF Section 7.2."""

from importlib import import_module
from pathlib import Path


if __name__ == "__main__":
    summary = import_module("03_summarize_separate_dataset_experiments")
    root = Path(__file__).resolve().parents[2] / "results" / "08_04_unified_dataset_experiments"
    summary.summarize(root, (1, 100, 1000))
