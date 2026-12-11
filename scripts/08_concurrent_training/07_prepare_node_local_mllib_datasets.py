"""Prepare the original-size MLlib input for each node's local RF model.

Write one Parquet partition per source node using the existing feature
vectors and train/test assignments. Verify the counts before publishing
the node datasets.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession


RESULTS = Path("/workspace/results")
INPUT_PATH = RESULTS / "05_01_mllib_training_dataset"
OUTPUT_PATH = RESULTS / "08_07_node_local_mllib_datasets"
EXPECTED_COUNTS = {
    ("spark-master", "train"): 862,
    ("spark-master", "test"): 247,
    ("spark-worker-1", "train"): 860,
    ("spark-worker-1", "test"): 247,
    ("spark-worker-2", "train"): 859,
    ("spark-worker-2", "test"): 245,
}


def prepare_node_local_datasets(output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Node dataset output already exists: {output_path}")

    spark = SparkSession.builder.appName("PrepareNodeLocalMLlibDatasets").master("local[1]").getOrCreate()
    try:
        spark.sparkContext.setLogLevel("WARN")
        dataset = spark.read.parquet(str(INPUT_PATH))

        with TemporaryDirectory(prefix=".node-local-mllib-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "parquet"
            dataset.coalesce(1).write.partitionBy("source_node").parquet(str(staged_path))
            saved = spark.read.parquet(str(staged_path))
            summary = saved.groupBy("source_node", "split").count().collect()
            counts = {(row.source_node, row.split): row["count"] for row in summary}
            if counts != EXPECTED_COUNTS:
                raise SystemExit(f"Unexpected node dataset counts: {counts}")
            staged_path.rename(output_path)

        print(f"{'Node':<18} {'Train':>6} {'Test':>6}")
        for node in sorted({node for node, _ in counts}):
            print(f"{node:<18} {counts[node, 'train']:>6} {counts[node, 'test']:>6}")
        print(f"Saved node datasets: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    prepare_node_local_datasets(OUTPUT_PATH)
