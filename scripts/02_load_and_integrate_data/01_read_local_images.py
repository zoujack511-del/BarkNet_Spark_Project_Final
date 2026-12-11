"""
Read a node's assigned images.

docker compose exec -T spark-master python3 - < scripts/02_load_and_integrate_data/01_read_local_images.py
docker compose exec -T spark-worker-1 python3 - < scripts/02_load_and_integrate_data/01_read_local_images.py
docker compose exec -T spark-worker-2 python3 - < scripts/02_load_and_integrate_data/01_read_local_images.py

Use --write-parquet to save the JPEG bytes and the source node in Parquet:
docker compose exec -T spark-master python3 /workspace/scripts/02_load_and_integrate_data/01_read_local_images.py --write-parquet

"""

import argparse
import socket
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import lit


def write_node_parquet(
    images: DataFrame, node: str, image_count: int, output_path: Path
) -> None:
    if not image_count:
        raise SystemExit(f"No JPEG images found on {node}.")
    if output_path.exists():
        raise SystemExit(f"Parquet output already exists: {output_path}")

    with TemporaryDirectory(prefix=f".{node}-", dir=output_path.parent) as temp_dir:
        staged_path = Path(temp_dir) / "parquet"
        node_images = images.withColumn("source_node", lit(node))
        node_images.write.mode("errorifexists").parquet(str(staged_path))
        saved_count = images.sparkSession.read.parquet(str(staged_path)).count()
        if saved_count != image_count:
            raise SystemExit(f"Expected {image_count} Parquet rows, found {saved_count}.")
        staged_path.rename(output_path)

    print(f"Saved Parquet: {output_path}")
    print(f"Saved image rows: {saved_count}")


def read_local_images(write_parquet: bool = False) -> None:
    node = socket.gethostname()
    spark = (
        SparkSession.builder.appName(f"LocalImageLoading-{node}")
        .master("local[1]")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        images = (
            spark.read.format("binaryFile")
            .option("recursiveFileLookup", "true")
            .option("pathGlobFilter", "*.jpg")
            .load("/workspace/local_data")
        )
        image_count = images.count()
        print(f"Node: {node}")
        print(f"Spark master: {spark.sparkContext.master}")
        print(f"Local images: {image_count}")
        images.printSchema()
        if write_parquet:
            output_path = Path("/workspace/results/02_01_node_datasets_to_parquet") / node
            write_node_parquet(images, node, image_count, output_path)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read node-local JPEGs with Spark.")
    parser.add_argument("--write-parquet", action="store_true", help="Save the node's Parquet dataset.")
    args = parser.parse_args()
    read_local_images(write_parquet=args.write_parquet)
