"""
Train and evaluate the CNN models with two Spark-distributed CPU processes.
Read the saved image index and use the same preprocessing, split, and metrics
for EfficientNet-B0 and ResNet50.
"""

import json
import os
import socket
import sys
from collections import defaultdict
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from PIL import Image
from pyspark.ml.torch.distributor import TorchDistributor
from pyspark.sql import SparkSession
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import models, transforms


RESULTS = Path("/workspace/results")
PROCESSED_INDEX = RESULTS / "03_02_processed_image_index"
WEIGHTS = Path("/workspace/model_weights")
WEIGHT_FILES = {
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet50": "resnet50-11ad3fa6.pth",
}
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 4
LEARNING_RATE = 0.0001
EPOCHS = 10
SEED = 42


class BarkImages(Dataset):
    def __init__(self, records: list[dict]) -> None:
        self.images = torch.empty((len(records), 3, *IMAGE_SIZE), dtype=torch.uint8)
        self.labels = torch.tensor([row["label"] for row in records], dtype=torch.long)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        resize = transforms.Resize(IMAGE_SIZE)
        to_tensor = transforms.PILToTensor()

        by_part = defaultdict(dict)
        for index, row in enumerate(records):
            by_part[row["binary_part"]][row["path"]] = (index, row["length"])

        for part, targets in by_part.items():
            parquet = pq.ParquetFile(RESULTS / part)
            for batch in parquet.iter_batches(batch_size=8, columns=["path", "content"]):
                for position, path in enumerate(batch.column(0).to_pylist()):
                    target = targets.pop(path, None)
                    if target is None:
                        continue
                    index, expected_bytes = target
                    payload = batch.column(1)[position].as_py()
                    if payload is None or len(payload) != expected_bytes:
                        raise ValueError(f"JPEG payload does not match the image index for {path}")
                    with Image.open(BytesIO(payload)) as jpeg:
                        self.images[index] = to_tensor(resize(jpeg.convert("RGB")))
                if not targets:
                    break
            if targets:
                raise ValueError(f"Missing JPEGs in {part}: {len(targets)}")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].to(dtype=torch.float32).div(255)
        return self.normalize(image), self.labels[index]


def build_model(model_name: str) -> nn.Module:
    weights_path = WEIGHTS / WEIGHT_FILES[model_name]
    model = models.get_model(model_name, weights=None)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    if model_name == "efficientnet_b0":
        model.features[-1].requires_grad_(True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    else:
        model.layer4.requires_grad_(True)
        model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def test_model(model: nn.Module, records: list[dict]) -> list[dict[str, int]]:
    loader = DataLoader(BarkImages(records), batch_size=BATCH_SIZE, num_workers=0)
    matrix = torch.zeros(4, dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predicted = model(images).argmax(dim=1)
            matrix += torch.bincount(2 * labels + predicted, minlength=4)
    return [
        {"label": index // 2, "prediction": index % 2, "count": count}
        for index, count in enumerate(matrix.tolist())
    ]


def train_distributed(
    model_name: str, train_records: list[dict], test_records: list[dict], epochs: int, model_path: str
) -> dict | None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    dist.init_process_group(backend="gloo")

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        hosts = [None] * world_size
        dist.all_gather_object(hosts, socket.gethostname())
        if rank == 0:
            print(f"Training hosts: {', '.join(hosts)}", flush=True)
            print(f"Loading {len(train_records)} training images from Parquet.", flush=True)

        train_data = BarkImages(train_records)
        sampler = DistributedSampler(train_data, shuffle=True, seed=SEED)
        loader = DataLoader(train_data, sampler=sampler, batch_size=BATCH_SIZE, num_workers=0)
        model = DistributedDataParallel(build_model(model_name))
        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            (param for param in model.parameters() if param.requires_grad), lr=LEARNING_RATE
        )

        dist.barrier()
        fit_start_epoch = time()
        started = perf_counter()
        for epoch in range(epochs):
            sampler.set_epoch(epoch)
            model.train()
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d) and not any(
                    param.requires_grad for param in module.parameters()
                ):
                    module.eval()

            stats = torch.zeros(3, dtype=torch.float64)
            for images, labels in loader:
                optimizer.zero_grad()
                outputs = model(images)
                loss = loss_function(outputs, labels)
                loss.backward()
                optimizer.step()

                stats[0] += loss.item() * labels.size(0)
                stats[1] += (outputs.argmax(dim=1) == labels).sum().item()
                stats[2] += labels.size(0)

            dist.all_reduce(stats)
            if rank == 0:
                loss, correct, count = stats.tolist()
                print(
                    f"Epoch {epoch + 1}/{epochs} | Loss: {loss / count:.4f} | "
                    f"Accuracy: {correct / count:.4f}",
                    flush=True,
                )

        dist.barrier()
        fit_seconds = perf_counter() - started
        fit_end_epoch = time()
        result = None
        if rank == 0:
            evaluation_started = perf_counter()
            prediction_counts = test_model(model.module, test_records)
            prediction_seconds = perf_counter() - evaluation_started
            torch.save(model.module.state_dict(), model_path)
            result = {
                "model": model_name,
                "epochs": epochs,
                "training_rows": len(train_records),
                "test_rows": len(test_records),
                "distributed_processes": world_size,
                "training_hosts": hosts,
                "batch_size_per_process": BATCH_SIZE,
                "processed_training_samples": sampler.total_size * epochs,
                "fit_seconds": fit_seconds,
                "fit_start_epoch": fit_start_epoch,
                "fit_end_epoch": fit_end_epoch,
                "prediction_seconds": prediction_seconds,
                "prediction_counts": prediction_counts,
            }
        dist.barrier()
        return result
    finally:
        dist.destroy_process_group()


def load_splits() -> tuple[list[dict], list[dict]]:
    index = pq.read_table(PROCESSED_INDEX, columns=["path", "length", "label", "split", "binary_part"])
    records = index.sort_by("path").to_pylist()
    train = [row for row in records if row["split"] == "train"]
    test = [row for row in records if row["split"] == "test"]
    if len(train) != 2581 or len(test) != 739 or len({row["path"] for row in records}) != 3320:
        raise SystemExit("The processed index does not match the expected train/test split.")
    return train, test


def train_on_workers(
    model_name: str, train: list[dict], test: list[dict], epochs: int, model_path: Path
) -> dict:
    def run_worker(*args):
        import sys
        from importlib import import_module

        sys.path.insert(0, "/workspace/scripts/06_cnn_training")
        return import_module("03_cnn_pipeline").train_distributed(*args)

    distributor = TorchDistributor(num_processes=2, local_mode=False, use_gpu=False)
    return distributor.run(run_worker, model_name, train, test, epochs, str(model_path))


def train_model(
    model_name: str, app_name: str, output_path: Path, *, event_log_dir: Path | None = None,
) -> None:
    if output_path.exists():
        raise SystemExit(f"CNN output already exists: {output_path}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    started = perf_counter()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_mllib_training"))
    evaluate_predictions = import_module("04_mllib_pipeline").evaluate_predictions
    train, test = load_splits()

    builder = (
        SparkSession.builder.appName(app_name)
        .master("spark://spark-master:7077")
        .config("spark.driver.host", "spark-master")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.executor.cores", "1")
        .config("spark.executor.memory", "1g")
        .config("spark.cores.max", "2")
        .config("spark.task.cpus", "1")
    )
    if event_log_dir is not None:
        builder.config("spark.eventLog.enabled", "true").config("spark.eventLog.dir", event_log_dir.as_uri())
    spark = builder.getOrCreate()

    try:
        spark.sparkContext.setLogLevel("WARN")
        with TemporaryDirectory(prefix=f".{model_name}-", dir=output_path.parent) as temp_dir:
            staged_path = Path(temp_dir) / "run"
            staged_path.mkdir()
            model_path = staged_path / "model.pt"
            metrics = train_on_workers(model_name, train, test, EPOCHS, model_path)
            if not metrics or not model_path.is_file():
                raise SystemExit("Distributed training did not return a model and test results.")
            predictions = metrics.pop("prediction_counts")
            if sum(row["count"] for row in predictions) != len(test):
                raise SystemExit("The prediction count differs from the test split size.")
            metrics.update(evaluate_predictions(predictions))
            metrics["spark_application_id"] = spark.sparkContext.applicationId
            metrics["total_seconds"] = perf_counter() - started
            (staged_path / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            staged_path.rename(output_path)

        print(f"Training rows: {metrics['training_rows']}")
        print(f"Test rows: {metrics['test_rows']}")
        print(f"Model fit seconds: {metrics['fit_seconds']:.3f}")
        print(f"accuracy: {metrics['accuracy']:.6f}")
        print(f"macro_f1: {metrics['macro_f1']:.6f}")
        print(f"Saved model and metrics: {output_path}")
    finally:
        spark.stop()
