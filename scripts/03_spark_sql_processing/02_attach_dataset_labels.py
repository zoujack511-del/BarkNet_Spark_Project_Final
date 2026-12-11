"""
Join the unified image index with the dataset labels

"""

from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession


RESULTS = Path("/workspace/results")
INDEX_PATH = RESULTS / "02_02_integrated_node_index"
OUTPUT_PATH = RESULTS / "03_02_processed_image_index"
METADATA_PATH = "/workspace/metadata/distributed_metadata.csv"
EXPECTED_COUNTS = {
    ("CHR", 0, "train"): 2131,
    ("CHR", 0, "test"): 593,
    ("EPB", 1, "train"): 450,
    ("EPB", 1, "test"): 146,
}


def attach_dataset_labels(output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Processed index already exists: {output_path}")

    spark = (
        SparkSession.builder.appName("AttachDatasetLabels")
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
        spark.read.parquet(str(INDEX_PATH)).createOrReplaceTempView("image_index")
        spark.read.option("header", True).csv(METADATA_PATH).createOrReplaceTempView("node_assignments")

        processed = spark.sql("""
            WITH valid_images AS (
                SELECT DISTINCT path, modificationTime, length, source_node, binary_part
                FROM image_index
                WHERE length > 0
                  AND path RLIKE '^file:/workspace/local_data/(CHR|EPB)/[^/]+[.]jpg$'
            )
            SELECT i.path, m.filename, m.species, m.tree_id,
                   CASE m.species WHEN 'CHR' THEN 0 WHEN 'EPB' THEN 1 END AS label,
                   m.split, m.subset, i.source_node, i.binary_part, i.modificationTime,
                   i.length, ROUND(i.length / 1048576.0, 2) AS size_mib
            FROM valid_images AS i
            LEFT JOIN node_assignments AS m
              ON i.source_node = CONCAT('spark-', m.node)
             AND i.path = CONCAT('file:/workspace/local_data/', m.species, '/', m.filename)
        """)
        processed.createOrReplaceTempView("processed_images")

        summary = spark.sql("""
            SELECT species, label, split, COUNT(*) AS images,
                   COUNT(DISTINCT path) AS unique_images,
                   COUNT_IF(tree_id IS NULL OR subset IS NULL OR subset NOT IN ('A', 'B')) AS invalid_rows
            FROM processed_images
            GROUP BY species, label, split
            ORDER BY species, split
        """).collect()
        counts = {(row["species"], row["label"], row["split"]): row["images"] for row in summary}
        if counts != EXPECTED_COUNTS or any(
            row["images"] != row["unique_images"] or row["invalid_rows"] for row in summary
        ):
            raise SystemExit(f"Processed records differ from the expected split: {counts}")

        with TemporaryDirectory(prefix=".processed-index-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "parquet"
            processed.write.mode("errorifexists").parquet(str(staged_path))
            saved_count = spark.read.parquet(str(staged_path)).count()
            if saved_count != sum(counts.values()):
                raise SystemExit(f"Unexpected processed index row count: {saved_count}")
            staged_path.rename(output_path)

        for (species, label, split), count in counts.items():
            print(f"{species} ({label}), {split}: {count} images")
        print(f"Processed image rows: {saved_count}")
        print(f"Saved processed index: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    attach_dataset_labels(OUTPUT_PATH)
