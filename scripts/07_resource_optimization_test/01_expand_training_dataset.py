"""Expand the MLlib training workload by 100 or 1000.

Assign replica IDs to each training record and keep one record per test
image. Save the combined Parquet dataset and check the number of copies per
image in each split.

"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession, functions as F


RESULTS = Path("/workspace/results")
DATASET = RESULTS / "05_01_mllib_training_dataset"


def expand_training_dataset(output_path: Path, scale: int = 1000) -> None:
    if output_path.exists():
        raise SystemExit(f"Expanded dataset already exists: {output_path}")

    spark = (
        SparkSession.builder.appName(f"ExpandMLlibTraining{scale}x")
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "1")
        .config("spark.executor.memory", "1g")
        .config("spark.cores.max", "2")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        original = spark.read.parquet(str(DATASET))
        replica_ids = spark.range(scale).withColumnRenamed("id", "replica_id")
        train = original.where(F.col("split") == "train").crossJoin(F.broadcast(replica_ids))
        test = original.where(F.col("split") == "test").withColumn("replica_id", F.lit(0).cast("long"))
        expanded = train.unionByName(test)

        with TemporaryDirectory(prefix=f".mllib-{scale}x-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "parquet"
            expanded.write.mode("errorifexists").parquet(str(staged_path))
            saved = spark.read.parquet(str(staged_path))
            summary = saved.groupBy("split", "path").count().groupBy("split").agg(
                F.count("*").alias("images"),
                F.sum("count").alias("rows"),
                F.min("count").alias("min_copies"),
                F.max("count").alias("max_copies"),
            ).collect()
            counts = {
                row.split: (row.images, row.rows, row.min_copies, row.max_copies)
                for row in summary
            }
            expected = {
                "train": (2581, 2581 * scale, scale, scale),
                "test": (739, 739, 1, 1),
            }
            if counts != expected:
                raise SystemExit(f"Unexpected counts in the expanded dataset: {counts}")
            staged_path.rename(output_path)

        print(f"Expanded training rows: {counts['train'][1]}")
        print(f"Test rows: {counts['test'][1]}")
        print(f"Saved expanded dataset: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replicate MLlib training rows.")
    parser.add_argument("--scale", type=int, choices=(100, 1000), default=1000)
    args = parser.parse_args()
    expand_training_dataset(RESULTS / f"07_01_mllib_dataset_{args.scale}x", args.scale)
