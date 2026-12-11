"""Run EfficientNet-B0 and ResNet50 together and compare their fitting times.

Start two Spark applications on the original unified dataset. Compare the
saved metrics with their single-application baselines and write Table 18's
measurements, including the observed overlap of the two training runs.
"""

import argparse
import csv
import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "08_concurrent_training"))
runner = import_module("01_run_separate_dataset_experiment")
OUTPUT = runner.PROJECT / "results" / "10_01_concurrent_cnn_experiment"
TRAIN_SCRIPT = "/workspace/scripts/10_concurrent_cnn_training/02_train_concurrent_cnn_model.py"
BASELINES = {"efficientnet_b0": "06_01_efficientnet_b0", "resnet50": "06_02_resnet50"}


def launch_models() -> None:
    runner.experiment_containers()
    OUTPUT.mkdir(exist_ok=False)
    subprocess.run(["setfacl", "-m", "u:1001:rwx", str(OUTPUT)], check=True)

    jobs = {}
    for model in BASELINES:
        output = f"/workspace/{(OUTPUT / model).relative_to(runner.PROJECT).as_posix()}"
        command = [
            "docker", "compose", "exec", "-T", "spark-master", "python3", "-u", TRAIN_SCRIPT,
            "--model", model, "--output", output,
        ]
        print(f"Starting {model}.", flush=True)
        with (OUTPUT / f"{model}.log").open("w", encoding="utf-8") as log:
            jobs[model] = subprocess.Popen(command, cwd=runner.PROJECT, stdout=log, stderr=subprocess.STDOUT)
    exit_codes = {model: job.wait() for model, job in jobs.items()}
    failures = {model: code for model, code in exit_codes.items() if code != 0}
    if failures:
        raise SystemExit(f"CNN training failed: {failures}. See the driver logs in {OUTPUT}.")


def summarize(baselines: dict) -> None:
    models = {
        name: json.loads((OUTPUT / name / "metrics.json").read_text(encoding="utf-8"))
        for name in BASELINES
    }
    fit_start = max(model["fit_start_epoch"] for model in models.values())
    fit_end = min(model["fit_end_epoch"] for model in models.values())
    overlap = fit_end - fit_start
    if overlap <= 0:
        raise SystemExit("The two CNN fitting intervals did not overlap.")
    attempts = runner.history_attempts({model["spark_application_id"] for model in models.values()})
    overall_start = min(attempt["startTimeEpoch"] for attempt in attempts.values())
    overall_end = max(attempt["endTimeEpoch"] for attempt in attempts.values())

    comparison = []
    for name, model in models.items():
        baseline = baselines[name]
        settings = ("model", "epochs", "training_rows", "test_rows", "distributed_processes", "batch_size_per_process")
        if any(model[key] != baseline[key] for key in settings) or set(model["training_hosts"]) != set(baseline["training_hosts"]):
            raise SystemExit(f"CNN training settings differ from the baseline: {name}")
        baseline_fit, concurrent_fit = baseline["fit_seconds"], model["fit_seconds"]
        change = 100 * (concurrent_fit / baseline_fit - 1)
        comparison.append((name, baseline_fit, concurrent_fit, change, baseline["accuracy"], model["accuracy"]))
        print(f"{name}: {baseline_fit:.2f} s alone, {concurrent_fit:.2f} s concurrent ({change:+.2f}%).")

    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "baseline_fit_seconds", "concurrent_fit_seconds", "fit_change_percent",
                         "baseline_accuracy", "concurrent_accuracy"))
        writer.writerows(comparison)

    summary = {"overall_seconds": (overall_end - overall_start) / 1000, "fit_overlap_seconds": overlap, "models": models}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"CNN fitting overlap: {summary['fit_overlap_seconds']:.2f} s")
    print(f"Saved experiment summary: {OUTPUT / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and compare concurrent CNN training.")
    parser.add_argument("--summarize", action="store_true", help="Summarize an existing run without relaunching it.")
    args = parser.parse_args()
    baselines = {
        name: json.loads((OUTPUT.parent / folder / "metrics.json").read_text(encoding="utf-8"))
        for name, folder in BASELINES.items()
    }
    if not args.summarize:
        launch_models()
    summarize(baselines)
