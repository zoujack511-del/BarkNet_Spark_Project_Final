"""Rebuild the tree-level A/B subsets for later experiment
Read data/metadata/train_test_split.csv. Within each species and split, assign
whole trees in descending order of image count to the smaller subset. Write
the new subset labels to data/metadata/dataset_metadata.csv. """

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def build_subsets(project_dir: Path) -> None:
    metadata_dir = project_dir / "data" / "metadata"
    split_path = metadata_dir / "train_test_split.csv"
    records = pd.read_csv(split_path, dtype={"tree_id": str})
    if set(records["split"]) != {"train", "test"}:
        raise SystemExit(f"Expected both train and test image records in {split_path}")

    records["subset"] = ""
    for _, group in records.groupby(["species", "split"]):
        tree_sizes = group.groupby("tree_id").size()
        tree_sizes = tree_sizes.sort_values(ascending=False, kind="quicksort")
        subset_loads = {"A": 0, "B": 0}
        subsets_by_tree = {}

        for tree_id, image_count in tree_sizes.items():
            subset = min(subset_loads, key=subset_loads.get)
            subsets_by_tree[tree_id] = subset
            subset_loads[subset] += image_count

        records.loc[group.index, "subset"] = group["tree_id"].map(subsets_by_tree)

    if not records["subset"].isin(("A", "B")).all():
        raise SystemExit("Some images do not have an A/B subset.")
    subsets_per_tree = records.groupby(["species", "tree_id"])["subset"].nunique()
    if subsets_per_tree.gt(1).any():
        raise SystemExit("A tree appears in both A and B.")

    output_path = metadata_dir / "dataset_metadata.csv"
    with TemporaryDirectory(dir=metadata_dir) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        records.to_csv(temp_path, index=False)
        temp_path.replace(output_path)

    image_counts = records.groupby(["split", "subset"]).size()
    for split in ("train", "test"):
        a_count = image_counts.get((split, "A"), 0)
        b_count = image_counts.get((split, "B"), 0)
        print(f"{split}: A={a_count}, B={b_count}")
    print(f"Dataset metadata saved to: {output_path.relative_to(project_dir)}")


if __name__ == "__main__":
    build_subsets(Path(__file__).resolve().parents[2])
