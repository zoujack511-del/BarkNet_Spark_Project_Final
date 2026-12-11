"""
Combine the three node-local Parquet datasets.

Run with --validate-content to check that every JPEG payload is present and
has the byte length recorded in the source file metadata.
Run with --write-index to save the unified image metadata and the relative
path of each source Parquet part. Read JPEG bytes from those source parts.

repartition(8) is used to reduce the number of output Parquet files

"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, input_file_name, length, substring_index


NODE_DATASETS = Path("/workspace/results/02_01_node_datasets_to_parquet")
INDEX_OUTPUT = NODE_DATASETS.parent / "02_02_integrated_node_index"
EXPECTED_COUNTS = {"spark-master": 1109, "spark-worker-1": 1107, "spark-worker-2": 1104}


def write_unified_index(unified: DataFrame, output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Index output already exists: {output_path}")

    image_index = unified.select("path", "modificationTime", "length", "source_node", "binary_part")
    with TemporaryDirectory(prefix=".integrated-index-", dir=output_path.parent) as temp_dir:
        staged_path = Path(temp_dir) / "parquet"
        image_index.repartition(8).write.mode("errorifexists").parquet(str(staged_path))
        saved = unified.sparkSession.read.parquet(str(staged_path))
        index_count = saved.count()
        if index_count != sum(EXPECTED_COUNTS.values()):
            raise SystemExit(f"Unexpected index row count: {index_count}")
        invalid_parts = saved.filter(
            col("binary_part").isNull() | ~col("binary_part").startswith(f"{NODE_DATASETS.name}/")
        ).count()
        if invalid_parts:
            raise SystemExit(f"Invalid source Parquet paths in the index: {invalid_parts}")
        staged_path.rename(output_path)

    print(f"Saved unified Parquet index: {output_path}")
    print(f"Index rows: {index_count}")


def integrate_node_datasets(
    validate_content: bool = False, index_output: Path | None = None
) -> None:
    spark = (
        SparkSession.builder.appName("IntegrateNodeParquet")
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
        node_images = [spark.read.parquet(str(NODE_DATASETS / node)) for node in EXPECTED_COUNTS]
        if index_output is not None:
            node_images = [
                images.withColumn("binary_part", substring_index(input_file_name(), "/", -3))
                for images in node_images
            ]
        master_images, worker_1_images, worker_2_images = node_images
        unified = master_images.unionByName(worker_1_images).unionByName(worker_2_images)

        counts = {
            row["source_node"]: row["count"]
            for row in unified.groupBy("source_node").count().collect()
        }
        print(f"Spark master: {spark.sparkContext.master}")
        for node, count in sorted(counts.items()):
            print(f"{node}: {count} images")
        print(f"Unified image count: {sum(counts.values())}")

        if counts != EXPECTED_COUNTS:
            raise SystemExit("The unified DataFrame does not match the expected node counts.")

        if validate_content:
            invalid_images = unified.filter(
                col("content").isNull()
                | col("length").isNull()
                | (col("length") <= 0)
                | (length(col("content")) != col("length"))
            ).count()
            print(f"Invalid binary records: {invalid_images}")
            if invalid_images:
                raise SystemExit("Some image payloads are missing or have an unexpected length.")

        if index_output is not None:
            write_unified_index(unified, index_output)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrate node-local Parquet datasets.")
    parser.add_argument(
        "--validate-content", action="store_true", help="Verify each image payload's length."
    )
    parser.add_argument("--write-index", action="store_true", help="Save the unified Parquet index.")
    args = parser.parse_args()
    integrate_node_datasets(
        validate_content=args.validate_content,
        index_output=INDEX_OUTPUT if args.write_index else None,
    )
