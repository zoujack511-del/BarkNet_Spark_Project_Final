"""Train and evaluate the random forest pipeline.

Fit 100 trees with a maximum depth of 10 on the original 14-element MLlib
vectors. Use the same training split, test split, and resources as the
logistic regression run. Save the fitted model and test metrics.
"""

from importlib import import_module
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier

mllib_pipeline = import_module("04_mllib_pipeline")
OUTPUT_PATH = mllib_pipeline.RESULTS / "05_03_random_forest"


def make_random_forest_pipeline() -> Pipeline:
    classifier = RandomForestClassifier(numTrees=100, maxDepth=10, seed=42)
    return Pipeline(stages=[classifier])


def train_random_forest(output_path: Path) -> None:
    mllib_pipeline.train_pipeline("MLlibRandomForest", make_random_forest_pipeline, output_path)


if __name__ == "__main__":
    train_random_forest(OUTPUT_PATH)
