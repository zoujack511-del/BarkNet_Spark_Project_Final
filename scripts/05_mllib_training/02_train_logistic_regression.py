"""Train and evaluate the logistic regression pipeline for PDF Section 6.1.

Fit the StandardScaler and LogisticRegression stages on the original training
split. Evaluate predictions on the held-out test split and save the fitted
pipeline, confusion matrix, class metrics, and model fitting time.
"""

from importlib import import_module
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler

mllib_pipeline = import_module("04_mllib_pipeline")
OUTPUT_PATH = mllib_pipeline.RESULTS / "05_02_logistic_regression"


def make_logistic_pipeline() -> Pipeline:
    scaler = StandardScaler(
        inputCol="features", outputCol="scaled_features", withMean=True, withStd=True
    )
    classifier = LogisticRegression(
        featuresCol="scaled_features", maxIter=100, regParam=0.01, standardization=False
    )
    return Pipeline(stages=[scaler, classifier])


def train_logistic_regression(output_path: Path) -> None:
    mllib_pipeline.train_pipeline("MLlibLogisticRegression", make_logistic_pipeline, output_path)


if __name__ == "__main__":
    train_logistic_regression(OUTPUT_PATH)
