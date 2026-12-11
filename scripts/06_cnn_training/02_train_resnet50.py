"""Train ResNet50 with two CPU processes"""

from importlib import import_module


if __name__ == "__main__":
    cnn = import_module("03_cnn_pipeline")
    cnn.train_model("resnet50", "CNNResNet50", cnn.RESULTS / "06_02_resnet50")
