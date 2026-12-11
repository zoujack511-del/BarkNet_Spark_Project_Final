"""
Read data/metadata/dataset_metadata.csv. Shuffle images within each species,
train/test split, and A/B subset using seed 42. Assign images in turn to the
master and two workers, then write data/metadata/distributed_metadata.csv.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


NODES = ("master", "worker-1", "worker-2")


def build_distributed_metadata(project_dir: Path) -> None:
    metadata_dir = project_dir / "data" / "metadata"
    records = pd.read_csv(metadata_dir / "dataset_metadata.csv", dtype={"tree_id": str})
    if records.empty or not records["path"].is_unique:
        raise SystemExit("The dataset manifest must contain unique image paths.")

    records["node"] = ""
    for _, group in records.groupby(["species", "split", "subset"]):
        shuffled_indices = group.sample(frac=1, random_state=42).index
        assignments = [NODES[index % len(NODES)] for index in range(len(group))]
        records.loc[shuffled_indices, "node"] = assignments

    if not records["node"].isin(NODES).all():
        raise SystemExit("Some images do not have a node assignment.")
    records["node_path"] = (
        "data/nodes/" + records["node"] + "/"
        + records["species"] + "/" + records["filename"]
    )
    if not records["node_path"].is_unique:
        raise SystemExit("Some images have the same destination within a node.")

    output_path = metadata_dir / "distributed_metadata.csv"
    with TemporaryDirectory(dir=metadata_dir) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        records.to_csv(temp_path, index=False)
        temp_path.replace(output_path)

    counts = pd.crosstab(records["node"], records["species"], margins=True, margins_name="Total")
    print(counts.to_string())
    print(f"Node assignments saved to: {output_path.relative_to(project_dir)}")


if __name__ == "__main__":
    build_distributed_metadata(Path(__file__).resolve().parents[2])
