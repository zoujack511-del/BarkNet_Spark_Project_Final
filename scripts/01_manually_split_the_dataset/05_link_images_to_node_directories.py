"""
Read data/metadata/distributed_metadata.csv and hard-link each image from
data/raw into its assigned node directory. 
exp.   data/raw/CHR/<filename>.jpg
   --->data/nodes/worker-2/CHR/<filename>.jpg
"""

import csv
from collections import Counter
from pathlib import Path


NODES = ("master", "worker-1", "worker-2")
SPECIES = ("CHR", "EPB")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def link_node_images(project_dir: Path) -> None:
    manifest = project_dir / "data" / "metadata" / "distributed_metadata.csv"
    raw_dir = project_dir / "data" / "raw"
    nodes_dir = project_dir / "data" / "nodes"
    links = {}
    counts = Counter()

    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            node, species, filename = row["node"], row["species"], row["filename"]
            if node not in NODES or species not in SPECIES or Path(filename).name != filename:
                raise SystemExit(f"Invalid node image assignment: {row}")

            source = project_dir / row["path"]
            destination = project_dir / row["node_path"]
            if destination != nodes_dir / node / species / filename:
                raise SystemExit(f"Unexpected destination: {destination}")
            species_dir = (raw_dir / species).resolve()
            if not source.is_file() or not source.resolve().is_relative_to(species_dir):
                raise SystemExit(f"Missing or invalid source image: {source}")
            if destination in links:
                raise SystemExit(f"Duplicate destination: {destination}")

            links[destination] = source
            counts[node] += 1

    if not links:
        raise SystemExit(f"No assignments found in {manifest}")

    for path in nodes_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path not in links:
            raise SystemExit(f"Unexpected image in node directory: {path}")

    for destination, source in links.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.hardlink_to(source)
        except FileExistsError:
            if destination.is_symlink() or not destination.samefile(source):
                raise SystemExit(f"Destination already contains a different file: {destination}")

    for node in NODES:
        print(f"{node}: {counts[node]} images")
    print(f"Total node-local images: {len(links)}")


if __name__ == "__main__":
    link_node_images(Path(__file__).resolve().parents[2])
