"""Prepare the common MLlib input dataset.

Convert the 14-element image feature arrays to MLlib vectors, retain the
class labels and original train/test and A/B assignments, and verify the
saved Parquet dataset before it is used for model training.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.ml.functions import array_to_vector, vector_to_array
from pyspark.ml.linalg import VectorUDT
from pyspark.sql import SparkSession, functions as F


RESULTS = Path("/workspace/results")
FEATURE_INPUT = RESULTS / "04_01_extracted_image_features"
OUTPUT_PATH = RESULTS / "05_01_mllib_training_dataset"
EXPECTED_COUNTS = {("train", 14): 2581, ("test", 14): 739}


def prepare_mllib_dataset(output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"MLlib dataset already exists: {output_path}")

    spark = (
        SparkSession.builder.appName("PrepareMLlibDataset")
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "1")
        .config("spark.executor.memory", "1g")
        .config("spark.cores.max", "2")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        images = spark.read.parquet(str(FEATURE_INPUT))
        vectorized = (
            images.withColumn("features", array_to_vector("image_features"))
            .withMetadata("features", images.schema["image_features"].metadata)
            .drop("image_features")
        )

        with TemporaryDirectory(prefix=".mllib-dataset-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "parquet"
            vectorized.write.mode("errorifexists").parquet(str(staged_path))
            saved = spark.read.parquet(str(staged_path))
            if saved.schema["features"].dataType != VectorUDT():
                raise SystemExit("The saved features are not MLlib vectors.")

            summary = saved.groupBy(
                "split", F.size(vector_to_array("features")).alias("dimensions")
            ).count().collect()
            counts = {(row["split"], row["dimensions"]): row["count"] for row in summary}
            if counts != EXPECTED_COUNTS:
                raise SystemExit(f"Unexpected split counts or vector dimensions: {counts}")

            overlap = (
                saved.groupBy("species", "tree_id")
                .agg(F.countDistinct("split").alias("split_count"))
                .where(F.col("split_count") > 1)
                .count()
            )
            if overlap:
                raise SystemExit(f"Trees found in both train and test splits: {overlap}")
            staged_path.rename(output_path)

        print(f"Training rows: {counts['train', 14]}")
        print(f"Test rows: {counts['test', 14]}")
        print("Vector dimensions: 14")
        print(f"Saved MLlib dataset: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    prepare_mllib_dataset(OUTPUT_PATH)
