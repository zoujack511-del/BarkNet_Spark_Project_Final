"""
Prepare the three tree-grouped validation folds.

"""

from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession, Window, functions as F


RESULTS = Path("/workspace/results")
DATASET = RESULTS / "05_01_mllib_training_dataset"
OUTPUT_PATH = RESULTS / "07_06_cv_training_folds"
TREE_KEY = ["species", "tree_id"]


def prepare_folds(output_path: Path) -> None:
    if output_path.exists():
        raise SystemExit(f"Cross-validation folds already exist: {output_path}")

    spark = (
        SparkSession.builder.appName("PrepareTreeCVFolds")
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
        dataset = spark.read.parquet(str(DATASET))
        train = dataset.where("split = 'train'")
        test = dataset.where("split = 'test'")
        order = Window.partitionBy("species").orderBy(F.xxhash64("tree_id", F.lit(42)), "tree_id")
        folds = train.select(*TREE_KEY).distinct().withColumn("fold", (F.row_number().over(order) - 1) % 3)
        training_folds = train.join(folds, TREE_KEY).select(
            "path", *TREE_KEY, "features", "label", "fold"
        )

        with TemporaryDirectory(prefix=".cv-folds-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "parquet"
            training_folds.write.mode("errorifexists").parquet(str(staged_path))
            saved = spark.read.parquet(str(staged_path))
            summary = saved.groupBy("fold", "species").agg(
                F.count("*").alias("images"), F.countDistinct("tree_id").alias("trees")
            ).orderBy("fold", "species").collect()
            if len(summary) != 6 or sum(row.images for row in summary) != 2581:
                raise SystemExit("The saved folds have an unexpected image distribution.")
            if sum(row.trees for row in summary) != 122:
                raise SystemExit("The saved folds have an unexpected tree distribution.")
            if saved.select(*TREE_KEY).distinct().join(test.select(*TREE_KEY).distinct(), TREE_KEY).take(1):
                raise SystemExit("A test tree appears in the cross-validation folds.")
            staged_path.rename(output_path)

        for row in summary:
            print(f"Fold {row.fold}, {row.species}: {row.images} images, {row.trees} trees")
        print("Cross-validation training rows: 2581")
        print(f"Saved training folds: {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    prepare_folds(OUTPUT_PATH)
