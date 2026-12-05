# Kidney-Disease-Classification-Research

Research project for kidney disease classification from CT scan images.
Compares transfer-learning baselines (VGG16, ResNet50) against a custom CNN.

## Dataset

Directory: `data/kidney_stone_classification_480/`

| Class | Images |
|-------|--------|
| Non-Stone | 240 |
| Stone | 240 |
| **Total** | **480** |

Image size: `224 x 224 x 3` (RGB). Two-class classification: Stone vs Non-Stone.

## Models compared

| Model | Type | Weights |
|-------|------|---------|
| VGG16 | Transfer learning | ImageNet |
| ResNet50 | Transfer learning | ImageNet |
| custom_cnn | Custom CNN | Scratch |

Defined in `params.yaml` under `MODELS: [vgg16, resnet50, custom_cnn]`.

## Pipeline stages

`main.py` runs the full training loop for each model through four stages:

1. **Data Ingestion** — download the dataset (Google Drive zip) and extract it to `data/kidney_stone_classification_480/`.
2. **Prepare Base Model** — build VGG16/ResNet50 with ImageNet weights + custom top, or build the custom CNN.
3. **Model Training** — train with augmentation, early stopping (patience 5), and checkpointing.
4. **Model Evaluation** — evaluate on the validation set and log metrics to `scores.json` / `artifacts/evaluation/{model}_metrics.json`.

Artifacts are written under `artifacts/` (data ingestion, base model, training, evaluation).

## Configuration

- `config/config.yaml` — artifact paths and the Google Drive source URL (`data_ingestion.source_URL`).
- `params.yaml` — hyperparameters:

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
  - custom_cnn
DROPOUT: 0.5
EARLY_STOPPING: True
PATIENCE: 5
```

## Results

Evaluation metrics logged in `scores.json`:

| Metric | Value |
|--------|-------|
| Loss | 0.4590 |
| Accuracy | 81.25% |

Per-model metrics are saved to `artifacts/evaluation/{model}_metrics.json`.

## Installation

```bash
pip install -e .
```

TensorFlow 2.12 requires Python <= 3.11; developed against that range.

## Usage

Run the full training pipeline for all models:

```bash
python main.py
```

Or start the FastAPI inference API:

```bash
python app.py
```

The API serves `templates/index.html` at `GET /` and accepts base64-encoded image POSTs for prediction (`PredictionPipeline`).

**Note:** You must set a real Google Drive file ID in `config/config.yaml`
(`data_ingestion.source_URL`) before running data ingestion.

## Project structure

```
Kidney-Disease-Classification-Research/
├── app.py                      # FastAPI inference API
├── main.py                     # Training pipeline entrypoint (4 stages x 3 models)
├── template.py
├── config.yaml                 # artifact paths + Google Drive source URL
├── params.yaml                 # hyperparameters
├── scores.json                 # aggregated evaluation metrics
├── requirements.txt
├── setup.py
├── data/
│   └── kidney_stone_classification_480/
│       ├── Non-Stone/   (240 images)
│       └── Stone/       (240 images)
├── experiments/
│   └── model_comparison.py
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_prepare_base_model.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── trials.ipynb
├── src/cnnClassifier/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── model_evaluation.py
│   │   ├── model_training.py
│   │   └── prepare_base_model.py
│   ├── config/configuration.py
│   ├── entity/config_entity.py
│   ├── pipeline/
│   │   ├── prediction.py
│   │   ├── stage_01_data_ingestion.py
│   │   ├── stage_02_prepare_base_model.py
│   │   ├── stage_03_model_training.py
│   │   └── stage_04_model_evaluation.py
│   ├── utils/common.py
│   └── constants/
├── templates/index.html        # API frontend
└── artifacts/                  # generated at runtime
```
