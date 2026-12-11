"""Measure distributed Random Forest alone or alongside three local models.

Run the unified model with one or two one-core executors. In mixed mode,
also start a local Random Forest application in each Spark container.
Save model metrics, application timing, and container resource samples.
"""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path
from urllib.request import urlopen


runner = import_module("01_run_separate_dataset_experiment")
local = import_module("09_run_node_local_experiment")
OUTPUT_DIR = runner.PROJECT / "results" / "08_10_mixed_training_experiments"


def used_executors(application_id: str) -> list[dict]:
    with urlopen(f"{runner.HISTORY_API}/{application_id}/allexecutors", timeout=5) as response:
        executors = json.load(response)
    return [
        {"id": row["id"], "host": row["hostPort"].rpartition(":")[0], "cores": row["totalCores"]}
        for row in executors if row["id"] != "driver" and row["totalTasks"] > 0
    ]


def run_mixed_experiment(scale: int, executors: int, mode: str, folder: Path) -> None:
    container_ids = runner.experiment_containers()
    folder.mkdir(parents=True, exist_ok=False)
    subprocess.run(["setfacl", "-m", "u:1001:rwx", str(folder)], check=True)

    output = f"/workspace/{(folder / 'unified').relative_to(runner.PROJECT).as_posix()}"
    commands = {"unified": [
        "docker", "compose", "exec", "-T", "spark-master", "spark-submit",
        "--master", "spark://spark-master:7077", "--driver-memory", "512m", runner.TRAIN_SCRIPT,
        "--dataset", "unified", "--model", "rf", "--scale", str(scale),
        "--executors", str(executors), "--output", output,
    ]}
    if mode == "mixed":
        commands.update({node: local.node_local_command(node, scale, folder) for node in runner.SERVICES})

    samples = runner.run_commands(commands, folder, container_ids)
    models = {
        name: json.loads((folder / name / "metrics.json").read_text(encoding="utf-8"))
        for name in commands
    }
    measurements, attempts = runner.measure_applications(folder, models, samples, "concurrent")
    unified_executors = used_executors(models["unified"]["spark_application_id"])
    hosts = {executor["host"] for executor in unified_executors}
    if len(unified_executors) != executors or len(hosts) != executors or any(
        executor["cores"] != 1 for executor in unified_executors
    ):
        raise SystemExit(f"Expected {executors} one-core executors on distinct workers. Found {unified_executors}.")

    for name, metrics in models.items():
        metrics["application_seconds"] = attempts[metrics["spark_application_id"]]["duration"] / 1000
        print(f"{name}: fit {metrics['fit_seconds']:.2f} s, accuracy {metrics['accuracy']:.2%}, "
              f"macro F1 {metrics['macro_f1']:.3f}")

    summary = {
        "scale": scale, "mode": mode, "executors": executors, "unified_executors": unified_executors,
        **measurements, "models": models,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Overall application time: {summary['overall_seconds']:.2f} s")
    print(f"Saved experiment summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the unified RF alone or concurrently with three local RF models.")
    parser.add_argument("--scale", type=int, choices=(1, 100), required=True)
    parser.add_argument("--executors", type=int, choices=(1, 2), required=True)
    parser.add_argument("--mode", choices=("alone", "mixed"), required=True)
    args = parser.parse_args()
    folder = OUTPUT_DIR / f"{args.scale}x_{args.executors}exec_{args.mode}"
    run_mixed_experiment(args.scale, args.executors, args.mode, folder)
