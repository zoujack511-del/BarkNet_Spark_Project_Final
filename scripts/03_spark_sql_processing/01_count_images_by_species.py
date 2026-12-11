"""Count images by species with Spark SQL

Read the unified Parquet index and save it to DataFrame, extract the parent directory from each image
path as the species code.

"""

from pyspark.sql import SparkSession


INDEX_PATH = "/workspace/results/02_02_integrated_node_index"
EXPECTED_COUNTS = {"CHR": 2724, "EPB": 596}


def count_images_by_species() -> None:
    spark = (
        SparkSession.builder.appName("CountImagesBySpecies")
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
        '''
        transform the parquet to dataframe
        '''
        spark.read.parquet(INDEX_PATH).createOrReplaceTempView("image_index")
        summary = spark.sql("""
            WITH images_with_species AS (
                SELECT regexp_extract(path, '/([^/]+)/[^/]+$', 1) AS species
                FROM image_index
            )
            SELECT species, COUNT(*) AS image_count
            FROM images_with_species
            GROUP BY species
            ORDER BY species
        """)
        counts = {row["species"]: row["image_count"] for row in summary.collect()}
        for species, count in counts.items():
            print(f"{species}: {count} images")
        print(f"Total images: {sum(counts.values())}")
        if counts != EXPECTED_COUNTS:
            raise SystemExit("Species counts differ from Table 1.")
    finally:
        spark.stop()


if __name__ == "__main__":
    count_images_by_species()
