# Kidney-Disease-Classification-Research

Research project for kidney disease classification from CT scan images.
Compares transfer-learning baselines (VGG16, ResNet50) against a custom CNN.

## Pipeline stages

1. **Data Ingestion** — download the dataset (Google Drive) and extract it.
2. **Prepare Base Model** — build VGG16/ResNet50 with ImageNet weights + custom top.
3. **Model Training** — train with augmentation, callbacks, checkpointing.
4. **Model Evaluation** — evaluate on the validation set, log metrics.

## Configuration

- `config/config.yaml` — artifact paths and the Google Drive source URL.
- `params.yaml` — image size (224x224x3), batch size (16), epochs, classes (2),
  augmentation flag, learning rate, weights.

## Install

```bash
pip install -e .
```

## Run

```bash
python main.py
```

or start the API:

```bash
python app.py
```

**Note:** You must set a real Google Drive file ID in `config/config.yaml`
(`data_ingestion.source_URL`) before running data ingestion. TensorFlow 2.12
requires Python <= 3.11; this repo was developed against that range.
