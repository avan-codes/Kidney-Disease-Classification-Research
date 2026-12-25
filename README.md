# Kidney Disease Classification — CT Scan (Stone vs Non-Stone)

Research project comparing **VGG16**, **ResNet50**, **GoogLeNet (Inception-v1)**, and a **Custom CNN** for binary kidney-stone classification from axial CT-scan images. Built with **PyTorch**, packaged as `cnnClassifier`, and trained/evaluated on a 3,364-image CT dataset (1,577 Stone / 1,787 Non-Stone) from Kaggle (`orvile/axial-ct-imaging-dataset-kidney-stone-detection`).

> ⚠️ **Not a medical device.** Not intended for clinical diagnosis. Results are research-grade and may not generalize to other hospitals/scanners.

---

## Table of Contents

- [Demo / Prediction](#demo--prediction)
- [Trained Models & Metrics](#trained-models--metrics)
- [Results & Figures](#results--figures)
- [Project Structure](#project-structure)
- [Setup on Your Own PC](#setup-on-your-own-pc)
- [Run the Full Pipeline](#run-the-full-pipeline)
- [Train a Model from Scratch](#train-a-model-from-scratch)
- [Evaluate a Trained Model](#evaluate-a-trained-model)
- [Run Inference on a Single Image](#run-inference-on-a-single-image)
- [Configuration](#configuration)
- [Hugging Face Models](#hugging-face-models)
- [Citation](#citation)
- [License](#license)

---

## Demo / Prediction

Run inference on any CT-scan image with a trained model:

```bash
# 1. Install the package
pip install -e .

# 2. Predict (defaults to VGG16 weights)
python -c "
from cnnClassifier.pipeline.prediction import PredictionPipeline
pred = PredictionPipeline(filename='path/to/ct_scan.jpg')
pred.predict()
"

# 3. Predict with a different architecture
python -c "
from cnnClassifier.pipeline.prediction import PredictionPipeline
pred = PredictionPipeline(
    filename='path/to/ct_scan.jpg',
    model_path='models/resnet50/model.pth',
    class_indices_path='models/resnet50/class_indices.json',
)
pred.predict()
```

`PredictionPipeline.predict()` prints the class (`Non-Stone` / `Stone`) and returns `[{"image": "<class>"}]`.

---

## Trained Models & Metrics

All models were trained for **20 epochs**, batch size **16**, image size **224×224×3**, Adam optimizer, `CrossEntropyLoss`, ImageNet transfer learning (except Custom CNN), dropout **0.3**, early stopping patience **5**. Train/val split: 80/20 (~2,691 train / ~673 val on the full 3,364-image dataset).

> 📋 The metrics table below reflects results from an earlier 480-image subset run. Re-run training on the full 3,364-image dataset for current numbers.

| Model | Accuracy | Precision | Recall | F1-score | Loss |
|-------|----------|-----------|--------|----------|------|
| **VGG16** | **0.823** | **0.854** | **0.823** | **0.823** | 0.412 |
| **GoogLeNet** | 0.792 | 0.795 | 0.792 | 0.792 | 0.501 |
| **ResNet50** | 0.740 | 0.779 | 0.740 | 0.734 | 0.489 |
| **Custom CNN** | 0.583 | 0.551 | 0.583 | 0.464 | 0.691 |

**Best model:** VGG16 (82.3% test accuracy).

Confusion matrices (test set) — rows = actual, columns = predicted:

| Model | TN (Non-Stone→Non-Stone) | FP (Non-Stone→Stone) | FN (Stone→Non-Stone) | TP (Stone→Stone) |
|-------|--------------------------|----------------------|----------------------|------------------|
| VGG16 | 39 | 2 | 15 | 40 |
| GoogLeNet | 39 | 12 | 8 | 37 |
| ResNet50 | 30 | 21 | 4 | 41 |
| Custom CNN | 54 | 2 | 38 | 2 |

Class mapping: `{ "Non-Stone": 0, "Stone": 1 }`.

---

## Results & Figures

Each trained model lives in `models/<arch>/` with its weights, metrics, training-history plot, confusion-matrix plot, class-index map, and model-card `README.md`.

| File | Description |
|------|-------------|
| `models/<arch>/model.pth` | Trained PyTorch weights (state_dict) |
| `models/<arch>/evaluation_metrics.json` | Test-set metrics + confusion matrix |
| `models/<arch>/training_history.json` | Per-epoch train/val loss & accuracy |
| `models/<arch>/class_indices.json` | Class → index mapping |
| `models/<arch>/training_history.png` | Training history curve |
| `models/<arch>/confusion_matrix.png` | Test-set confusion matrix |
| `models/<arch>/README.md` | Per-model Hugging Face model card |

### VGG16

![VGG16 training history](models/vgg16/training_history.png)

![VGG16 confusion matrix](models/vgg16/confusion_matrix.png)

### GoogLeNet

![GoogLeNet training history](models/googlenet/training_history.png)

![GoogLeNet confusion matrix](models/googlenet/confusion_matrix.png)

### ResNet50

![ResNet50 training history](models/resnet50/training_history.png)

![ResNet50 confusion matrix](models/resnet50/confusion_matrix.png)

### Custom CNN

![Custom CNN training history](models/custom_cnn/training_history.png)

![Custom CNN confusion matrix](models/custom_cnn/confusion_matrix.png)

---

## Project Structure

```
Kidney-Disease-Classification-Research/
├── README.md                      # this file
├── main.ipynb                     # Colab training notebook
├── main.py                        # entry script (placeholder)
├── params.yaml                    # hyperparameters (epochs, batch, lr, dropout…)
├── config/config.yaml             # paths for data, artifacts, results
├── setup.py / pyproject.toml      # package: cnnClassifier
├── requirements.txt               # pip dependencies
├── .gitignore
├── data/                          # dataset (gitignored; not committed)
│   ├── kidney_stone_classification_480/   # Non-Stone/ , Stone/
│   └── kidney_stone_split/    # train/ val/ test/
├── models/                        # trained weights + metrics + figures (per arch)
│   ├── vgg16/
│   ├── resnet50/
│   ├── googlenet/
│   └── custom_cnn/
├── results/                       # metrics + figures output dir
│   ├── metrics/                   # per-model metrics JSON
│   └── figures/                   # per-model plots PNG
├── artifacts/                     # pipeline run artifacts (data_ingestion, prepare_base_model, training)
├── logs/                          # running_logs.log
├── src/cnnClassifier/
│   ├── components/
│   │   ├── data_ingestion.py      # Kaggle download + train/val/test split
│   │   ├── prepare_base_model.py  # build/load backbone + custom head
│   │   ├── model_training.py      # training loop + early stopping + plots
│   │   └── model_evaluation.py    # test-set eval + confusion matrix
│   ├── config/
│   │   └── configuration.py       # ConfigurationManager (reads config.yaml/params.yaml)
│   ├── entity/config_entity.py    # dataclass configs per stage
│   ├── pipeline/
│   │   ├── stage_01_data_ingestion.py
│   │   ├── stage_02_prepare_base_model.py
│   │   ├── stage_03_model_training.py
│   │   ├── stage_04_model_evaluation.py
│   │   └── prediction.py          # single-image inference
│   └── utils/common.py            # read_yaml, create_directories, decodeImage…
└── dataset/                       # raw dataset placeholder
```

> `data/`, `artifacts/`, `results/`, `logs/`, and `*.pth` weights are gitignored — weights are distributed via Hugging Face instead.

---

## Setup on Your Own PC

### 1. Clone the repo

```bash
git clone https://github.com/avan-codes/Kidney-Disease-Classification-Research.git
cd Kidney-Disease-Classification-Research
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .          # installs the cnnClassifier package
```

`requirements.txt` includes:
- `tensorflow>=2.12.0`, `torch` (training backend), `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`, `python-box==6.0.2`, `pyYAML`, `ensure==1.0.2`, `joblib`, `scipy`, `fastapi`, `uvicorn`, `gdown`, `kagglehub`, `notebook`

If you hit an externally-managed environment error (e.g. Kali/Debian), use:
```bash
pip install -r requirements.txt --break-system-packages
pip install -e . --break-system-packages
```

### 4. Get the dataset

The project downloads the dataset automatically from Kaggle during the data-ingestion stage:

```
orvile/axial-ct-imaging-dataset-kidney-stone-detection
```

Set your Kaggle credentials first (needed by `kagglehub`):

```bash
# Option A: kagglehub (used by the pipeline)
pip install kagglehub
# then in Python:
import kagglehub
kagglehub.dataset_download("orvile/axial-ct-imaging-dataset-kidney-stone-detection")

# Option B: classic Kaggle API
mkdir -p ~/.kaggle
# place your kaggle.json in ~/.kaggle/ and chmod 600
```

Or place your own CT images under `data/kidney_stone_classification_480/Non-Stone/` and `data/kidney_stone_classification_480/Stone/`.

---

## Run the Full Pipeline

The package is organized as 4 pipeline stages. Run them in order:

```bash
# Stage 1 — Data ingestion (download + split train/val/test)
python -m cnnClassifier.pipeline.stage_01_data_ingestion

# Stage 2 — Prepare base model (build backbone + head for a given architecture)
python -m cnnClassifier.pipeline.stage_02_prepare_base_model

# Stage 3 — Model training (train + early stopping + save weights + plots)
python -m cnnClassifier.pipeline.stage_03_model_training

# Stage 4 — Model evaluation (test-set metrics + confusion matrix)
python -m cnnClassifier.pipeline.stage_04_model_evaluation
```

Each stage reads `config/config.yaml` and `params.yaml` and writes to `artifacts/` and `results/`.

---

## Train a Model from Scratch

Train any of the four architectures by passing the model name:

```bash
python -c "
from cnnClassifier.pipeline.stage_03_model_training import ModelTrainingPipeline
for m in ['vgg16', 'resnet50', 'googlenet', 'custom_cnn']:
    ModelTrainingPipeline(model_name=m).main()
"
```

Or train one at a time:

```bash
python -c "
from cnnClassifier.pipeline.stage_03_model_training import ModelTrainingPipeline
ModelTrainingPipeline(model_name='vgg16').main()
"
```

Outputs land in:
- `artifacts/training/<model>_model.pth` — weights
- `artifacts/training/<model>_class_indices.json` — class map
- `results/metrics/<model>_metrics.json` — test metrics
- `results/figures/<model>_training_history.png`, `confusion_matrix.png`

To use your own dataset, point `config/data_ingestion.unzip_dir` in `config/config.yaml` to your image folder (subfolders = classes).

---

## Evaluate a Trained Model

```bash
python -c "
from cnnClassifier.pipeline.stage_04_model_evaluation import EvaluationPipeline
EvaluationPipeline(model_name='vgg16').main()
"
```

Writes `results/metrics/<model>_metrics.json` (accuracy, precision, recall, F1, loss, confusion matrix, classification report).

---

## Run Inference on a Single Image

```python
from cnnClassifier.pipeline.prediction import PredictionPipeline

# Default (VGG16)
pred = PredictionPipeline(filename='data/kidney_stone_classification_480/Stone/1.jpg')
pred.predict()   # prints: Stone

# Any architecture
pred = PredictionPipeline(
    filename='my_scan.jpg',
    model_path='models/googlenet/model.pth',
    class_indices_path='models/googlenet/class_indices.json',
)
pred.predict()
```

Preprocessing: resize to 224×224, normalize with ImageNet mean/std (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`), run through the model, take `argmax`, map index → label via `class_indices.json`.

---

## Configuration

### `params.yaml`

```yaml
AUGMENTATION: True
IMAGE_SIZE: [224, 224, 3]
BATCH_SIZE: 16
INCLUDE_TOP: False
EPOCHS: 20
CLASSES: 2
WEIGHTS: imagenet
LEARNING_RATE: 0.001
MODELS:
  - vgg16
  - resnet50
  - googlenet
  - custom_cnn
DROPOUT: 0.3
EARLY_STOPPING: True
PATIENCE: 5
```

### `config/config.yaml`

Controls artifact root, Kaggle dataset name, data paths, base-model paths, training paths, and results directories. Edit `data_ingestion.kaggle_dataset` to switch datasets.

---

## Hugging Face Models

Trained weights are also hosted on Hugging Face (user `pranjalsaini`), each with `model.pth`, `evaluation_metrics.json`, `training_history.json`, `class_indices.json`, and a model-card `README.md`:

| Model | HF Repo |
|-------|---------|
| VGG16 | https://huggingface.co/pranjalsaini/kidney-disease-vgg16 |
| ResNet50 | https://huggingface.co/pranjalsaini/kidney-disease-resnet50 |
| GoogLeNet | https://huggingface.co/pranjalsaini/kidney-disease-googlenet |
| Custom CNN | https://huggingface.co/pranjalsaini/kidney-disease-custom-cnn |

Download weights directly in Python:

```python
import torch
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="pranjalsaini/kidney-disease-vgg16",
    filename="model.pth",
    repo_type="model",
)
state_dict = torch.load(path, map_location="cpu")
```

---

## Citation

If you use this project or its models, please cite:

```bibtex
@misc{kidney-disease-classification-research,
  author = {Pranjal Saini},
  title = {Kidney Disease Classification Research},
  year = {2026},
  url = {https://github.com/avan-codes/Kidney-Disease-Classification-Research}
}
```

---

## License

MIT License. See `pyproject.toml` / `setup.py` for package metadata.

---

## Disclaimer

This is an academic research project trained on the 3,364-image kidney CT-scan dataset (1,577 Stone / 1,787 Non-Stone). Performance may not generalize to other scanners, protocols, or patient populations. **Do not use for medical diagnosis or treatment decisions.**
