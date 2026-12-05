import json
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.utils.common import save_json
from cnnClassifier import logger

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class _FolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        for i, cls in enumerate(sorted(d for d in os.listdir(root)
                                       if os.path.isdir(os.path.join(root, d)))):
            self.class_to_idx[cls] = i
            cls_dir = os.path.join(root, cls)
            for f in sorted(os.listdir(cls_dir)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_dir, f), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def val_transform(img, size):
    img = img.resize(size, Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    tensor = torch.from_numpy(arr)
    m = torch.tensor(MEAN, dtype=tensor.dtype).view(3, 1, 1)
    s = torch.tensor(STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - m) / s


class Evaluation:
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _valid_generator(self):
        data_dir = Path(self.config.training_data)
        img_size = tuple(self.config.params_image_size[:2])
        bs = self.config.params_batch_size

        val_ds = _FolderDataset(data_dir, transform=lambda img: val_transform(img, img_size))
        n = len(val_ds)
        idx = list(range(n))
        random.seed(42)
        random.shuffle(idx)
        split = int(0.8 * n)
        val_idx = idx[split:]
        val_subset = torch.utils.data.Subset(val_ds, val_idx)
        self.val_loader = DataLoader(
            val_subset, batch_size=bs, shuffle=False, num_workers=0
        )
        self.class_to_idx = val_ds.class_to_idx

    def load_model(self, path: Path):
        return torch.load(path, weights_only=False)

    def evaluation(self):
        self.model = self.load_model(self.config.path_of_model)
        self.model.to(self.device)
        self.model.eval()
        self._valid_generator()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        val_loss = total_loss / total
        val_acc = correct / total

        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
        rec = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)

        self.metrics = {
            "loss": val_loss,
            "accuracy": val_acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
        }
        self.save_score()
        self.save_confusion_matrix(cm)
        logger.info("Evaluation metrics: " + str(self.metrics))

    def save_score(self):
        save_json(path=Path(self.config.metrics_path), data=self.metrics)
        logger.info("Saved metrics to " + str(self.config.metrics_path))

    def save_confusion_matrix(self, cm):
        figures_dir = Path(self.config.figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        model_name = self.config.params_model
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=["Non-Stone", "Stone"],
            yticklabels=["Non-Stone", "Stone"],
            ylabel="True label",
            xlabel="Predicted label",
            title=f"{model_name} - Confusion Matrix",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        fig.tight_layout()
        plot_path = figures_dir / f"{model_name}_confusion_matrix.png"
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        logger.info("Saved confusion matrix plot to " + str(plot_path))
