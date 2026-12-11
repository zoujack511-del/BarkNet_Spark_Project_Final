"""
Build an inventory of CHR and EPB images.
Scan data/raw, read the species and tree ID from each image filename, and
save filename, species, tree_id, and path to data/metadata/raw_image_inventory.csv.
"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory


SPECIES = ("CHR", "EPB")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FIELDS = ("filename", "species", "tree_id", "path")


def build_inventory(project_dir: Path) -> None:
    raw_dir = project_dir / "data" / "raw"
    records = []

    for species in SPECIES:
        species_dir = raw_dir / species
        image_paths = sorted(
            path for path in species_dir.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
        )
        if not image_paths:
            raise SystemExit(f"No images found in {species_dir}")

        tree_ids = set()
        for path in image_paths:
            fields = path.stem.split("_", maxsplit=2)
            if len(fields) != 3 or not fields[0].isdigit() or fields[1] != species:
                raise SystemExit(f"Unexpected filename in {species_dir}: {path.name}")

            tree_id = fields[0]
            tree_ids.add(tree_id)
            records.append({
                "filename": path.name,
                "species": species,
                "tree_id": tree_id,
                "path": path.relative_to(project_dir).as_posix(),
            })

        print(f"{species}: {len(image_paths)} images, {len(tree_ids)} trees")

    output_path = project_dir / "data" / "metadata" / "raw_image_inventory.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
        temp_path.replace(output_path)

    print(f"Total images: {len(records)}")
    print(f"Inventory saved to: {output_path.relative_to(project_dir)}")


if __name__ == "__main__":
    build_inventory(Path(__file__).resolve().parents[2])
