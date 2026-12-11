"""Tune one MLlib pipeline with tree-grouped cross-validation.

Test nine parameter combinations on the three saved training folds. Select
the best mean weighted F1, refit on the full training split, and evaluate
the chosen pipeline on the original test split.
"""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession


RESULTS = Path("/workspace/results")
FOLDS = RESULTS / "07_06_cv_training_folds"
DATASET = RESULTS / "05_01_mllib_training_dataset"
OUTPUT_DIR = RESULTS / "07_07_mllib_hyperparameter_tuning"


def build_pipeline_grid(model_name: str):
    if model_name == "lr":
        pipeline = import_module("02_train_logistic_regression").make_logistic_pipeline()
        model = pipeline.getStages()[-1]
        grid = (
            ParamGridBuilder()
            .addGrid(model.regParam, [0.001, 0.01, 0.1])
            .addGrid(model.elasticNetParam, [0.0, 0.5, 1.0])
        )
    else:
        pipeline = import_module("03_train_random_forest").make_random_forest_pipeline()
        model = pipeline.getStages()[-1]
        grid = (
            ParamGridBuilder()
            .addGrid(model.numTrees, [50, 100, 150])
            .addGrid(model.maxDepth, [5, 10, 15])
        )
    return pipeline, grid.build()


def tune_model(model_name: str, output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Tuning output already exists: {output_path}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    evaluate_predictions = import_module("04_mllib_pipeline").evaluate_predictions

    spark = (
        SparkSession.builder.appName(f"BarkNetCrossValidation-{model_name}")
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "2")
        .config("spark.executor.memory", "1024m")
        .config("spark.cores.max", "4")
        .config("spark.dynamicAllocation.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        train = spark.read.parquet(str(FOLDS)).select("features", "label", "fold").repartition(4).cache()
        test = spark.read.parquet(str(DATASET)).where("split = 'test'").select("features", "label")
        train_count, test_count = train.count(), test.count()
        if (train_count, test_count) != (2581, 739):
            raise SystemExit(f"Unexpected train/test counts: {train_count}, {test_count}")

        pipeline, param_maps = build_pipeline_grid(model_name)
        evaluator = MulticlassClassificationEvaluator(metricName="f1")
        validator = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=param_maps,
            evaluator=evaluator,
            numFolds=3,
            foldCol="fold",
            parallelism=1,
            seed=42,
        )

        print(f"Testing {len(param_maps)} parameter combinations across 3 folds.", flush=True)
        started = perf_counter()
        fitted = validator.fit(train)
        fit_seconds = perf_counter() - started

        candidates = [
            {
                "parameters": {param.name: value for param, value in params.items()},
                "mean_weighted_f1": float(score),
            }
            for params, score in zip(param_maps, fitted.avgMetrics, strict=True)
        ]
        best = max(candidates, key=lambda row: row["mean_weighted_f1"])
        predictions = fitted.bestModel.transform(test).select("label", "prediction").cache()
        counts = predictions.groupBy("label", "prediction").count().collect()
        if sum(row["count"] for row in counts) != test_count:
            raise SystemExit("The prediction count differs from the original test split size.")
        test_metrics = evaluate_predictions(counts)
        test_metrics["weighted_f1"] = evaluator.evaluate(predictions)
        metrics = {
            "model": model_name,
            "spark_application_id": spark.sparkContext.applicationId,
            "training_rows": train_count,
            "test_rows": test_count,
            "folds": 3,
            "executor_memory_mib": 1024,
            "executor_cores": 2,
            "total_executor_cores": 4,
            "selection_metric": "weighted_f1",
            "candidates": candidates,
            "best": best,
            "cv_fit_seconds": fit_seconds,
            "test": test_metrics,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".tune-{model_name}-", dir=output_path.parent) as temp_dir:
            staged = Path(temp_dir) / "run"
            staged.mkdir()
            fitted.bestModel.write().save(str(staged / "model"))
            (staged / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            staged.rename(output_path)

        print(f"Selected parameters: {best['parameters']}")
        print(f"Validation weighted F1: {best['mean_weighted_f1']:.6f}")
        print(f"Test accuracy: {test_metrics['accuracy']:.6f}")
        print(f"Test weighted F1: {test_metrics['weighted_f1']:.6f}")
        print(f"Test macro F1: {test_metrics['macro_f1']:.6f}")
        print(f"Saved tuned model and metrics: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune an MLlib model with three training folds.")
    parser.add_argument("--model", choices=("lr", "rf"), required=True)
    args = parser.parse_args()
    tune_model(args.model, OUTPUT_DIR / args.model)
