---
language:
- en
license: mit
tags:
- kidney-disease
- ct-scan
- classification
- medical-imaging
- pytorch
- transfer-learning
- computer-vision
- healthcare
datasets:
- kidney_stone_classification_480
model-index:
- name: VGG16 Kidney Disease Classifier
  results: []
---

# VGG16 Kidney Disease Classifier

Kidney disease (kidney stone) classification from CT scan images. Binary classifier:
**Stone** vs **Non-Stone**.

## Model details

- **Architecture:** VGG16 (transfer learning, ImageNet weights)
- **Framework:** PyTorch
- **Input:** 224 x 224 x 3 RGB CT scan image
- **Output:** 2 classes — `Non-Stone` (0), `Stone` (1)
- **Class indices:** {"Non-Stone": 0, "Stone": 1}
- **Weights file:** `.pth` (PyTorch state_dict)
- **Epochs trained:** 16

## Evaluation metrics (test set)

| Metric | Value |
|---|---|
| Accuracy | 0.8229166666666666 |
| Loss | 0.4115854154030482 |
| Precision | 0.8540839947089948 |
| Recall | 0.8229166666666666 |
| F1-score | 0.8231664858021341 |

Confusion matrix (test set):

| | Predicted Non-Stone | Predicted Stone |
|---|---|---|
| **Actual Non-Stone** | 39 | 2 |
| **Actual Stone** | 15 | 40 |

Best validation epoch: epoch 4 — val_acc 0.75, val_loss 0.5765.

Per-class breakdown is available in `evaluation_metrics.json` in the repo files.

## Usage

```python
import torch
from torchvision import transforms
from PIL import Image

# Instantiate the VGG16 architecture matching the saved state_dict, then:
state_dict = torch.hub.load_state_dict_from_url(
    "https://huggingface.co/pranjalsaini/kidney-disease-vgg16/resolve/main/model.pth",
    map_location="cpu",
)
model.load_state_dict(state_dict)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

image = Image.open("ct_scan.jpg").convert("RGB")
input_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)
    probs = torch.softmax(output, dim=1)
    predicted = torch.argmax(probs, dim=1).item()

class_names = ["Non-Stone", "Stone"]
print("Prediction:", class_names[predicted])
print("Confidence:", f"{probs[0][predicted].item():.2%}")
```

### Via the project's prediction pipeline

This model is part of the
[Kidney-Disease-Classification-Research](https://github.com/avan-codes/Kidney-Disease-Classification-Research)
project.

## Files

- `model.pth` — trained PyTorch model weights (state_dict)
- `evaluation_metrics.json` — per-model evaluation results
- `training_history.json` — per-epoch train/val metrics
- `class_indices.json` — class-to-index mapping
- `training_history.png`, `confusion_matrix.png` — training plots
- `README.md` — this model card

## Limitations

- Trained on a single dataset (480 CT scan images); results may not generalize
  to other hospitals/scanners.
- Binary classification only (Stone vs Non-Stone); no stone type or severity.
- Not a medical device; not intended for clinical diagnosis.

## Citation

```bibtex
@misc{kidney-disease-classification-research,
  author = {Pranjal Saini},
  title = {Kidney Disease Classification Research},
  year = {2026},
  url = {https://huggingface.co/pranjalsaini/kidney-disease-vgg16}
}
```

