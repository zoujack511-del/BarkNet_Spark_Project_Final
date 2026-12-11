"""Run one Spark SQL shuffle partition trial.

Use the 1000x training records for the same window, aggregation, join, and
sort in each trial. Keep four executor cores and disable adaptive execution
so Spark uses the requested shuffle partition count.

"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, Window, functions as F


RESULTS = Path("/workspace/results")
DATASET = RESULTS / "07_01_mllib_dataset_1000x"
OUTPUT_DIR = RESULTS / "07_05_sql_shuffle_partitions"
JOB_GROUP = "shuffle-query"


def completed_tasks(spark: SparkSession) -> int:
    tracker = spark.sparkContext.statusTracker()
    stage_ids = set()
    for job_id in tracker.getJobIdsForGroup(JOB_GROUP):
        job = tracker.getJobInfo(job_id)
        if job is not None:
            stage_ids.update(job.stageIds)
    stages = [tracker.getStageInfo(stage_id) for stage_id in stage_ids]
    return sum(stage.numCompletedTasks for stage in stages if stage is not None)


def run_shuffle_trial(partitions: int, output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Shuffle trial output already exists: {output_path}")

    spark = (
        SparkSession.builder.appName(f"BarkNetSQLShuffleP{partitions}")
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "2")
        .config("spark.executor.memory", "1024m")
        .config("spark.cores.max", "4")
        .config("spark.dynamicAllocation.enabled", "false")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")
        .config("spark.sql.shuffle.partitions", str(partitions))
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        started = perf_counter()
        train = spark.read.parquet(str(DATASET)).where("split = 'train'").select(
            "species", "tree_id", "subset", vector_to_array("features")[0].alias("feature")
        )
        tree_window = Window.partitionBy("species", "tree_id")
        centered = train.withColumn("tree_mean", F.avg("feature").over(tree_window))
        trees = centered.groupBy("species", "tree_id", "subset").agg(
            F.count("*").alias("samples"),
            F.avg("feature").alias("mean_feature"),
            F.stddev_pop("feature").alias("feature_sd"),
            F.avg(F.abs(F.col("feature") - F.col("tree_mean"))).alias("mean_abs_deviation"),
        )
        species = trees.groupBy("species").agg(F.avg("mean_feature").alias("species_mean"))
        query = trees.join(species, "species").orderBy("species", "mean_feature", "tree_id", "subset")

        spark.sparkContext.setJobGroup(JOB_GROUP, "Tree feature statistics and species join")
        rows = query.collect()
        elapsed = perf_counter() - started
        task_count = completed_tasks(spark)
        sample_count = sum(row.samples for row in rows)
        if sample_count != 2_581_000 or task_count == 0:
            raise SystemExit("The shuffle trial returned an unexpected sample or task count.")

        metrics = {
            "spark_application_id": spark.sparkContext.applicationId,
            "shuffle_partitions": partitions,
            "query_time_seconds": elapsed,
            "completed_tasks": task_count,
            "training_rows": sample_count,
            "output_rows": len(rows),
            "executor_memory_mib": 1024,
            "executor_cores": 2,
            "total_executor_cores": 4,
            "aqe": False,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
            file.write("\n")

        print(f"Shuffle partitions: {partitions}")
        print(f"Query seconds: {elapsed:.3f}")
        print(f"Completed query tasks: {task_count}")
        print(f"Saved metrics: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one Spark SQL shuffle trial.")
    parser.add_argument("--partitions", type=int, choices=(4, 8, 16, 32, 200), required=True)
    args = parser.parse_args()
    run_shuffle_trial(args.partitions, OUTPUT_DIR / f"partitions_{args.partitions:03d}.json")
