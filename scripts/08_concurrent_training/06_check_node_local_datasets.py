"""Check the local JPEG files visible inside each Spark container.

Run this script from the Docker host. Compare each container's image paths
with the node assignments and verify the original train and test counts.
"""

import csv
import subprocess
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA = Path("/workspace/local_data")
EXPECTED_COUNTS = {"master": (862, 247), "worker-1": (860, 247), "worker-2": (859, 245)}


def main() -> None:
    manifest = PROJECT_ROOT / "data/metadata/distributed_metadata.csv"
    assignments = {node: {} for node in EXPECTED_COUNTS}
    assigned_images = set()

    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            node, split = row["node"], row["split"]
            image = f"{row['species']}/{row['filename']}"
            if node not in assignments or split not in ("train", "test") or image in assigned_images:
                raise SystemExit(f"Invalid or duplicate image assignment: {row}")
            assignments[node][image] = split
            assigned_images.add(image)

    print(f"{'Node':<12} {'Train':>6} {'Test':>6} {'Total':>6}")
    for node, expected_counts in EXPECTED_COUNTS.items():
        output = subprocess.run(
            ["docker", "compose", "exec", "-T", f"spark-{node}", "find", str(LOCAL_DATA),
             "-type", "f", "-iname", "*.jpg", "-print0"],
            cwd=PROJECT_ROOT, stdout=subprocess.PIPE, text=True, check=True,
        ).stdout
        visible = {Path(path).relative_to(LOCAL_DATA).as_posix() for path in output.split("\0") if path}
        expected = assignments[node]
        missing, extra = expected.keys() - visible, visible - expected.keys()
        if missing or extra:
            raise SystemExit(
                f"{node}: {len(missing)} missing and {len(extra)} unexpected images. "
                f"Missing examples: {sorted(missing)[:3]}; unexpected examples: {sorted(extra)[:3]}"
            )

        counts = Counter(expected.values())
        train, test = counts["train"], counts["test"]
        if (train, test) != expected_counts:
            raise SystemExit(f"{node}: found {(train, test)} train/test rows, expected {expected_counts}.")
        print(f"{node:<12} {train:>6} {test:>6} {train + test:>6}")

    print("All three containers match their local dataset assignments.")


if __name__ == "__main__":
    main()
