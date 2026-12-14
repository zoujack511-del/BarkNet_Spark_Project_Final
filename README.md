## 1. Environment Requirements

The project was developed using the following environment:

- Windows with Hyper-V
- Ubuntu virtual machine
- Docker and Docker Compose
- Apache Spark 4.0.0
- Python and PySpark
- PyTorch and Torchvision

The Spark cluster consists of one Master and two Worker nodes. Each Worker is configured with 2 CPU cores and 2 GiB of Spark memory.

## 2. Dataset Download and Preparation

The original dataset is not included in this repository due to its large file size.

Download BarkNet 1.0 from Mendeley Data:

https://data.mendeley.com/datasets/zgr7r2r4nt/1

This project uses two tree species from the dataset:

| Species Code | Number of Images |
|---|---:|
| CHR | 2,724 |
| EPB | 596 |
| **Total** | **3,320** |

After downloading and extracting the dataset, select the images belonging to CHR and EPB. Run the scripts in `01_manually_split_the_dataset` to distribute the images across the three nodes.

The original filenames should be preserved because they contain tree IDs and species labels.

## 3. Start the Spark Cluster

**Clone the repository:**

```bash
git clone https://github.com/zoujack511-del/BarkNet_Spark_Project_Final.git
cd BarkNet_Spark_Project_Final
```

**Start the Docker containers:**

```bash
docker compose up -d
```

**Check the container status:**

```bash
docker compose ps
```

Open the Spark Master Web UI using port 8080 of the host or virtual machine. Make sure both Worker nodes are active before running the experiments.

## 4. Instructions for Running the Project

The scripts are organized into numbered directories under `scripts/` according to the project workflow.

| Directory | Description |
|---|---|
| `01_manually_split_the_dataset` | Distribute the original images across the three nodes. |
| `02_load_and_integrate_data` | Load local datasets, convert them into Parquet format, and integrate them into a unified dataset. |
| `03_spark_sql_processing` | Perform data cleaning, partitioning, and Spark SQL processing. |
| `04_feature_extraction` | Extract image features and prepare the machine learning datasets. |
| `05_mllib_training` | Train and evaluate Logistic Regression and Random Forest models. |
| `06_cnn_training` | Train EfficientNet-B0 and ResNet50 using distributed deep learning. |
| `07_resource_optimization_test` | Investigate executor memory, CPU allocation, shuffle partitions, and hyperparameter tuning. |
| `08_concurrent_training` | Perform concurrent training on separate, unified, and node-local datasets, including mixed local and distributed execution. |
| `09_concurrent_resource_optimization` | Investigate resource optimization during concurrent execution. |
| `10_concurrent_cnn_training` | Run concurrent distributed deep learning experiments. |

Complete the data preparation stages (01–04) before running the machine learning experiments. The subsequent experiments can be selected according to the required experimental scenario and available computing resources.

The retained experimental results are available in the `results/` directory. Detailed experimental configurations and comparative analyses are provided in the final project report.  
