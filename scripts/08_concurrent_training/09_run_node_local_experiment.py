"""Run each node's Random Forest sequentially or concurrently from the VM.

Launch one Spark Local Mode application inside each container. Save model
metrics, application timing, fit overlap, and Docker resource samples.
"""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path


runner = import_module("01_run_separate_dataset_experiment")
OUTPUT_DIR = runner.PROJECT / "results" / "08_09_node_local_experiments"
TRAIN_SCRIPT = "/workspace/scripts/08_concurrent_training/08_train_node_local_random_forest.py"


def node_local_command(node: str, scale: int, folder: Path) -> list[str]:
    output = f"/workspace/{(folder / node).relative_to(runner.PROJECT).as_posix()}"
    return [
        "docker", "compose", "exec", "-T", node, "spark-submit",
        "--master", "local[1]", "--driver-memory", "512m", TRAIN_SCRIPT,
        "--scale", str(scale), "--output", output,
    ]


def run_node_experiment(scale: int, mode: str, folder: Path) -> None:
    container_ids = runner.experiment_containers()
    folder.mkdir(parents=True, exist_ok=False)
    subprocess.run(["setfacl", "-m", "u:1001:rwx", str(folder)], check=True)

    commands = {node: node_local_command(node, scale, folder) for node in runner.SERVICES}

    samples = []
    if mode == "sequential":
        for node, command in commands.items():
            samples.extend(runner.run_commands({node: command}, folder, container_ids))
    else:
        samples = runner.run_commands(commands, folder, container_ids)

    models = {
        node: json.loads((folder / node / "metrics.json").read_text(encoding="utf-8"))
        for node in commands
    }
    measurements, attempts = runner.measure_applications(folder, models, samples, mode)
    for node, metrics in models.items():
        metrics["application_seconds"] = attempts[metrics["spark_application_id"]]["duration"] / 1000
        print(f"{node}: fit {metrics['fit_seconds']:.2f} s, accuracy {metrics['accuracy']:.2%}, "
              f"macro F1 {metrics['macro_f1']:.3f}")

    summary = {"mode": mode, "scale": scale, **measurements, "models": models}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Overall application time: {summary['overall_seconds']:.2f} s")
    print(f"All-node fitting overlap: {summary['fit_overlap_seconds']:.2f} s")
    print(f"Saved experiment summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run independent node-local Random Forest training.")
    parser.add_argument("--scale", type=int, choices=(1, 100), required=True)
    parser.add_argument("--mode", choices=("sequential", "concurrent"), required=True)
    args = parser.parse_args()
    run_node_experiment(args.scale, args.mode, OUTPUT_DIR / f"{args.scale}x_{args.mode}")
