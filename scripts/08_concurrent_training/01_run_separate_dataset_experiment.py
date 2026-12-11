"""Run and measure the separate-data LR and RF pair.
Run this launcher on the VM. Start the two Spark applications sequentially
or concurrently, sample the three Spark containers with Docker Stats, and
read completed application times from the Spark History Server.
"""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from statistics import mean
from time import sleep, time
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT / "results" / "08_01_separate_dataset_experiments"
TRAIN_SCRIPT = "/workspace/scripts/08_concurrent_training/02_train_mllib_experiment.py"
HISTORY_API = "http://127.0.0.1:18081/api/v1/applications"
SERVICES = ("spark-master", "spark-worker-1", "spark-worker-2")


def container_sample(container_ids: list[str]) -> dict[str, float]:
    raw = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}", *container_ids],
        text=True,
        timeout=15,
    )
    cpu_percent = 0.0
    memory_mib = 0.0
    for line in raw.splitlines():
        stats = json.loads(line)
        cpu_percent += float(stats["CPUPerc"].removesuffix("%"))
        used = stats["MemUsage"].split("/", 1)[0].strip()
        value, unit = re.fullmatch(r"([\d.]+)\s*(B|KiB|MiB|GiB)", used).groups()
        memory_mib += float(value) * {"B": 1 / 1024**2, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[unit]
    return {"epoch": time(), "aggregate_cpu_percent": cpu_percent, "cluster_memory_mib": memory_mib}


def run_group(
    models: tuple[str, ...], scale: int, folder: Path, container_ids: list[str], dataset: str,
    executor_memory_mib: int,
) -> list[dict]:
    commands = {}
    for model in models:
        output = f"/workspace/{(folder / model).relative_to(PROJECT).as_posix()}"
        commands[model] = [
            "docker", "compose", "exec", "-T", "spark-master", "python3", "-u", TRAIN_SCRIPT,
            "--model", model, "--scale", str(scale), "--dataset", dataset,
            "--executor-memory-mib", str(executor_memory_mib), "--output", output,
        ]
    return run_commands(commands, folder, container_ids)


def run_commands(commands: dict[str, list[str]], folder: Path, container_ids: list[str]) -> list[dict]:
    jobs = {}
    for name, command in commands.items():
        print(f"Starting {name}.", flush=True)
        with (folder / f"{name}.log").open("w", encoding="utf-8") as log:
            jobs[name] = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)

    samples = []
    while any(job.poll() is None for job in jobs.values()):
        samples.append(container_sample(container_ids))
    for name, job in jobs.items():
        if job.returncode:
            raise SystemExit(f"{name} failed with exit code {job.returncode}. See {folder / (name + '.log')}")
    return samples


def history_attempts(app_ids: set[str]) -> dict:
    for _ in range(20):
        with urlopen(HISTORY_API, timeout=5) as response:
            apps = json.load(response)
        completed = {
            app["id"]: attempt
            for app in apps if app["id"] in app_ids
            for attempt in app["attempts"] if attempt["completed"]
        }
        if completed.keys() == app_ids:
            return completed
        sleep(2)
    raise SystemExit("The History Server did not return all completed applications.")


def experiment_containers() -> list[str]:
    with urlopen(HISTORY_API, timeout=5) as response:
        json.load(response)
    container_ids = subprocess.check_output(
        ["docker", "compose", "ps", "-q", *SERVICES], cwd=PROJECT, text=True
    ).splitlines()
    if len(container_ids) != len(SERVICES):
        raise SystemExit("Start the Spark master and both workers first.")
    return container_ids


def measure_applications(folder: Path, models: dict, samples: list[dict], mode: str) -> tuple[dict, dict]:
    with (folder / "resources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("epoch", "aggregate_cpu_percent", "cluster_memory_mib"))
        writer.writeheader()
        writer.writerows(samples)

    attempts = history_attempts({metrics["spark_application_id"] for metrics in models.values()})
    windows = [(row["startTimeEpoch"] / 1000, row["endTimeEpoch"] / 1000) for row in attempts.values()]
    active = [sample for sample in samples if any(start <= sample["epoch"] <= end for start, end in windows)]
    if not active:
        raise SystemExit("No Docker Stats samples fell within the Spark application times.")

    if mode == "sequential":
        overall_seconds = sum(row["duration"] for row in attempts.values()) / 1000
    else:
        overall_seconds = max(end for _, end in windows) - min(start for start, _ in windows)
    overlap = 0.0
    if len(models) > 1:
        last_fit_start = max(run["fit_start_epoch"] for run in models.values())
        first_fit_end = min(run["fit_end_epoch"] for run in models.values())
        overlap = max(0.0, first_fit_end - last_fit_start)

    measurements = {
        "overall_seconds": overall_seconds,
        "fit_overlap_seconds": overlap,
        "average_aggregate_cpu_percent": mean(row["aggregate_cpu_percent"] for row in active),
        "mean_cluster_memory_mib": mean(row["cluster_memory_mib"] for row in active),
        "peak_cluster_memory_mib": max(row["cluster_memory_mib"] for row in active),
        "resource_samples": len(active),
    }
    return measurements, attempts


def run_experiment(
    scale: int, mode: str, folder: Path, dataset: str = "separate", *, executor_memory_mib: int = 512,
) -> None:
    container_ids = experiment_containers()
    folder.mkdir(parents=True, exist_ok=False)
    subprocess.run(["setfacl", "-m", "u:1001:rwx", str(folder)], check=True)
    groups = (("lr",), ("rf",)) if mode == "sequential" else (("lr", "rf"),)
    samples = []
    for models in groups:
        samples.extend(run_group(models, scale, folder, container_ids, dataset, executor_memory_mib))

    models = {
        model: json.loads((folder / model / "metrics.json").read_text(encoding="utf-8"))
        for model in ("lr", "rf")
    }
    measurements, attempts = measure_applications(folder, models, samples, mode)
    summary = {
        "mode": mode,
        "scale": scale,
        "dataset": dataset,
        "executor_memory_mib": executor_memory_mib,
        **measurements,
        "models": {
            name: {
                "spark_application_id": run["spark_application_id"],
                "subset": run["dataset_subset"],
                "training_rows": run["training_rows"],
                "test_rows": run["test_rows"],
                "fit_seconds": run["fit_seconds"],
                "application_seconds": attempts[run["spark_application_id"]]["duration"] / 1000,
            }
            for name, run in models.items()
        },
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, model in summary["models"].items():
        print(f"{name.upper()} fit seconds: {model['fit_seconds']:.2f}")
    print(f"Overall application seconds: {summary['overall_seconds']:.2f}")
    print(f"Saved experiment summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the separate-data LR and RF experiment.")
    parser.add_argument("--scale", type=int, choices=(1, 1000), required=True)
    parser.add_argument("--mode", choices=("sequential", "concurrent"), required=True)
    args = parser.parse_args()
    run_experiment(args.scale, args.mode, OUTPUT_DIR / f"{args.scale}x_{args.mode}")
