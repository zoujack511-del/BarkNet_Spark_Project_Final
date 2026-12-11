"""
Train and evaluate an MLlib pipeline on unified or node-local BarkNet features.
"""

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

from pyspark.ml import Pipeline
from pyspark.sql import Row, SparkSession, functions as F


RESULTS = Path("/workspace/results")
DATASET = RESULTS / "05_01_mllib_training_dataset"
SPECIES = ("CHR", "EPB")


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_predictions(prediction_counts: list[Row]) -> dict[str, object]:
    matrix = [[0, 0], [0, 0]]
    for row in prediction_counts:
        matrix[int(row["label"])][int(row["prediction"])] = row["count"]

    class_metrics = {}
    for index, species in enumerate(SPECIES):
        correct = matrix[index][index]
        precision = ratio(correct, sum(row[index] for row in matrix))
        recall = ratio(correct, sum(matrix[index]))
        class_metrics[species] = {
            "precision": precision,
            "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
        }

    metrics = {
        "accuracy": ratio(matrix[0][0] + matrix[1][1], sum(map(sum, matrix))),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix,
        "confusion_matrix_label_order": list(SPECIES),
    }
    for metric in ("precision", "recall", "f1"):
        metrics[f"macro_{metric}"] = sum(row[metric] for row in class_metrics.values()) / len(SPECIES)
    return metrics


def train_pipeline(
    app_name: str,
    make_pipeline: Callable[[], Pipeline],
    output_path: Path,
    *,
    dataset_path: Path = DATASET,
    replication_factor: int = 1,
    executor_memory_mib: int = 512,
    executor_cores: int = 1,
    total_executor_cores: int = 2,
    subset: str | None = None,
    event_log_dir: Path | None = None,
    save_model: bool = True,
    local_mode: bool = False,
    expected_counts: tuple[int, int] | None = None,
) -> None:
    if output_path.exists():
        raise SystemExit(f"Model output already exists: {output_path}")

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.dynamicAllocation.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
    )
    if local_mode:
        builder.master("local[1]")
    else:
        (
            builder.master("spark://spark-master:7077")
            .config("spark.driver.host", "spark-master")
            .config("spark.driver.bindAddress", "0.0.0.0")
            .config("spark.executor.cores", str(executor_cores))
            .config("spark.executor.memory", f"{executor_memory_mib}m")
            .config("spark.cores.max", str(total_executor_cores))
        )
    if event_log_dir is not None:
        builder.config("spark.eventLog.enabled", "true").config("spark.eventLog.dir", event_log_dir.as_uri())
    spark = builder.getOrCreate()

    try:
        spark.sparkContext.setLogLevel("WARN")
        dataset = spark.read.parquet(str(dataset_path))
        if subset is not None:
            dataset = dataset.where(F.col("subset") == subset)
        expected_train, expected_test = expected_counts or {None: (2581, 739), "A": (1288, 372), "B": (1293, 367)}[subset]
        train = dataset.where(F.col("split") == "train").select("features", "label")
        if local_mode and replication_factor > 1:
            train = train.crossJoin(F.broadcast(spark.range(replication_factor))).drop("id")
        train = train.repartition(4).cache()
        test = dataset.where(F.col("split") == "test").select("features", "label").repartition(4).cache()
        train_count, test_count = train.count(), test.count()
        if (train_count, test_count) != (expected_train * replication_factor, expected_test):
            raise SystemExit(f"Unexpected training and test counts: {train_count}, {test_count}")
        print(f"Fitting on {train_count} rows.", flush=True)
        driver_memory = spark.sparkContext.getConf().get("spark.driver.memory", "1g")
        if local_mode:
            resources = {"spark_master": spark.sparkContext.master}
            print(f"Spark mode: {resources['spark_master']}, driver memory: {driver_memory}", flush=True)
        else:
            resources = {
                "executor_memory_mib": executor_memory_mib,
                "executor_cores": executor_cores,
                "total_executor_cores": total_executor_cores,
            }
            print(
                f"Spark executors: {executor_memory_mib} MiB and {executor_cores} cores each, "
                f"{total_executor_cores} total cores",
                flush=True,
            )

        pipeline = make_pipeline()
        fit_start_epoch = time()
        started = perf_counter()
        fitted = pipeline.fit(train)
        fit_seconds = perf_counter() - started
        fit_end_epoch = time()

        prediction_counts = fitted.transform(test).groupBy("label", "prediction").count().collect()
        if sum(row["count"] for row in prediction_counts) != test_count:
            raise SystemExit("The prediction count differs from the test split size.")
        metrics = evaluate_predictions(prediction_counts)
        metrics.update({
            "spark_application_id": spark.sparkContext.applicationId,
            "training_rows": train_count,
            "test_rows": test_count,
            "fit_seconds": fit_seconds,
            "fit_start_epoch": fit_start_epoch,
            "fit_end_epoch": fit_end_epoch,
            "dataset_subset": subset,
            "replication_factor": replication_factor,
            "driver_memory": driver_memory,
            **resources,
        })

        with TemporaryDirectory(prefix=f".{output_path.name}-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "run"
            staged_path.mkdir()
            if save_model:
                fitted.write().save(str(staged_path / "model"))
            (staged_path / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            staged_path.rename(output_path)

        print(f"Training rows: {train_count}")
        print(f"Test rows: {test_count}")
        print(f"Model fit seconds: {fit_seconds:.3f}")
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            print(f"{metric}: {metrics[metric]:.6f}")
        saved = "model and metrics" if save_model else "metrics"
        print(f"Saved {saved}: {output_path}")
    finally:
        spark.stop()
