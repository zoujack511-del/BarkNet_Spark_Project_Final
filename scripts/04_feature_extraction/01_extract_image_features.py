"""
Extract the 14 image features.
Join the processed image index with the node-local JPEG records. Resize
each image to 256 by 256 pixels and compute RGB, GLCM, and grayscale
statistics. Save one labeled feature vector per image as Parquet again.

"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import ArrayType, DoubleType
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy


RESULTS = Path("/workspace/results")
PROCESSED_INDEX = RESULTS / "03_02_processed_image_index"
NODE_DATASETS = RESULTS / "02_01_node_datasets_to_parquet"
FEATURE_OUTPUT = RESULTS / "04_01_extracted_image_features"
IMAGE_KEYS = ["path", "source_node"]
TEXTURE_PROPERTIES = (
    "contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"
)
FEATURE_NAMES = (
    "red_mean", "green_mean", "blue_mean",
    "red_std", "green_std", "blue_std",
    *TEXTURE_PROPERTIES,
    "grayscale_entropy", "grayscale_std",
)


def extract_image_features(content: bytes) -> list[float]:
    with Image.open(BytesIO(content)) as jpeg:
        resized = jpeg.convert("RGB").resize((256, 256))
        rgb = np.array(resized, dtype=np.uint8, copy=True)
        gray = np.array(resized.convert("L"), dtype=np.uint8, copy=True)

    rgb_means = rgb.mean(axis=(0, 1))
    rgb_stds = rgb.std(axis=(0, 1))
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    texture = [graycoprops(glcm, name).mean() for name in TEXTURE_PROPERTIES]
    values = (
        *rgb_means, *rgb_stds, *texture, shannon_entropy(gray), gray.std()
    )
    if not np.isfinite(values).all():
        raise ValueError("An image produced a non-finite feature value.")
    return [float(value) for value in values]


def write_image_features(
    metadata: DataFrame, node_images: DataFrame, output_path: Path, expected_rows: int
) -> None:
    if output_path.exists():
        raise SystemExit(f"Feature output already exists: {output_path}")
    if metadata.count() != expected_rows:
        raise SystemExit(f"Expected {expected_rows} metadata rows.")

    matching = node_images.join(F.broadcast(metadata), IMAGE_KEYS)
    matches = matching.agg(
        F.count("*").alias("images"), F.countDistinct(*IMAGE_KEYS).alias("unique_images")
    ).first()
    if matches.images != expected_rows or matches.unique_images != expected_rows:
        raise SystemExit("The processed index and JPEG records do not match one-to-one.")
    print(f"Extracting features from {matches.images} matched images.", flush=True)

    extract = F.udf(extract_image_features, ArrayType(DoubleType(), containsNull=False))
    features = matching.select(
        *metadata.columns,
        extract("content").alias("image_features", metadata={"feature_names": list(FEATURE_NAMES)}),
    )

    with TemporaryDirectory(prefix=".image-features-", dir=output_path.parent) as temp_dir:
        staged_path = Path(temp_dir) / "parquet"
        features.repartition(4).write.mode("errorifexists").parquet(str(staged_path))
        saved = metadata.sparkSession.read.parquet(str(staged_path))
        invalid = F.col("image_features").isNull() | (F.size("image_features") != len(FEATURE_NAMES))
        checks = saved.agg(F.count("*").alias("images"), F.count_if(invalid).alias("invalid")).first()
        if checks.images != expected_rows or checks.invalid:
            raise SystemExit("The saved feature dataset has incorrect counts or vector lengths.")
        staged_path.rename(output_path)

    print(f"Feature rows: {checks.images}")
    print(f"Features per image: {len(FEATURE_NAMES)}")
    print(f"Saved image features: {output_path}")


def main() -> None:
    spark = (
        SparkSession.builder.appName("BarkNetImageFeatureExtraction")
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "1")
        .config("spark.executor.memory", "1g")
        .config("spark.cores.max", "2")
        .config("spark.sql.shuffle.partitions", "4")
        # Bound the amount of JPEG data serialized for each Python UDF batch.
        .config("spark.sql.execution.python.udf.maxRecordsPerBatch", "8")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")
        metadata = spark.read.parquet(str(PROCESSED_INDEX))
        node_images = spark.read.parquet(
            *(str(NODE_DATASETS / node) for node in ("spark-master", "spark-worker-1", "spark-worker-2"))
        ).select(*IMAGE_KEYS, "content")
        write_image_features(metadata, node_images, FEATURE_OUTPUT, expected_rows=3320)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
