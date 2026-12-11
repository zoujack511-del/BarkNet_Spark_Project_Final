"""
Read data/metadata/raw_image_inventory.csv. 
Shuffle the sorted tree IDs within each species using seed 42, 
assign 80 percent of the trees to training, and
save the image records with a split label to data/metadata/train_test_split.csv.
"""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


INVENTORY_FIELDS = ("filename", "species", "tree_id", "path")


def build_split(project_dir: Path) -> None:
    metadata_dir = project_dir / "data" / "metadata"
    inventory_path = metadata_dir / "raw_image_inventory.csv"
    with inventory_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(INVENTORY_FIELDS):
            raise SystemExit(f"Unexpected inventory columns in {inventory_path}")
        records = list(reader)
    if not records:
        raise SystemExit(f"No image records found in {inventory_path}")

    trees_by_species = defaultdict(set)
    for record in records:
        trees_by_species[record["species"]].add(record["tree_id"])

    rng = random.Random(42)
    training_trees = {}
    for species in sorted(trees_by_species):
        tree_ids = sorted(trees_by_species[species])
        rng.shuffle(tree_ids)
        training_count = int(len(tree_ids) * 0.8)
        training_trees[species] = set(tree_ids[:training_count])

    for record in records:
        if record["tree_id"] in training_trees[record["species"]]:
            record["split"] = "train"
        else:
            record["split"] = "test"

    output_path = metadata_dir / "train_test_split.csv"
    with TemporaryDirectory(dir=metadata_dir) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=(*INVENTORY_FIELDS, "split"))
            writer.writeheader()
            writer.writerows(records)
        temp_path.replace(output_path)

    image_counts = Counter(record["split"] for record in records)
    train_tree_count = sum(map(len, training_trees.values()))
    test_tree_count = sum(map(len, trees_by_species.values())) - train_tree_count
    print(f"Training: {image_counts['train']} images, {train_tree_count} trees")
    print(f"Test: {image_counts['test']} images, {test_tree_count} trees")
    print(f"Split saved to: {output_path.relative_to(project_dir)}")


if __name__ == "__main__":
    build_split(Path(__file__).resolve().parents[2])
