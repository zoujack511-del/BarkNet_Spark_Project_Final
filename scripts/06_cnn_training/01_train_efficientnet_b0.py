"""Train EfficientNet-B0 with two CPU processes"""

from importlib import import_module


if __name__ == "__main__":
    cnn = import_module("03_cnn_pipeline")
    cnn.train_model("efficientnet_b0", "CNNEfficientNetB0", cnn.RESULTS / "06_01_efficientnet_b0")
