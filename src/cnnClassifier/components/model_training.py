import os
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnnClassifier.entity.config_entity import TrainingConfig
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


def _pil_resize(img, size):
    return img.resize(size, Image.BILINEAR)


def _pil_to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def _normalize(tensor, mean, std):
    m = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    s = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - m) / s


def train_transform(img, size):
    img = _pil_resize(img, size)
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.rotate(random.uniform(-10, 10), resample=Image.BILINEAR)
    return _normalize(_pil_to_tensor(img), MEAN, STD)


def val_transform(img, size):
    img = _pil_resize(img, size)
    return _normalize(_pil_to_tensor(img), MEAN, STD)


class Training:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_base_model(self):
        self.model = torch.load(self.config.updated_base_model_path, weights_only=False)
        self.model.to(self.device)

    def train_valid_generator(self):
        data_dir = Path(self.config.training_data)
        img_size = tuple(self.config.params_image_size[:2])
        bs = self.config.params_batch_size

        train_ds = _FolderDataset(data_dir, transform=lambda img: train_transform(img, img_size))
        val_ds = _FolderDataset(data_dir, transform=lambda img: val_transform(img, img_size))

        n = len(train_ds)
        idx = list(range(n))
        random.seed(42)
        random.shuffle(idx)
        split = int(0.8 * n)
        train_idx, val_idx = idx[:split], idx[split:]

        train_subset = torch.utils.data.Subset(train_ds, train_idx)
        val_subset = torch.utils.data.Subset(val_ds, val_idx)

        self.train_loader = DataLoader(
            train_subset, batch_size=bs, shuffle=True, num_workers=0
        )
        self.val_loader = DataLoader(
            val_subset, batch_size=bs, shuffle=False, num_workers=0
        )
        self.class_to_idx = train_ds.class_to_idx

        indices_path = Path(self.config.class_indices_path)
        indices_path.parent.mkdir(parents=True, exist_ok=True)
        with open(indices_path, "w") as f:
            json.dump(self.class_to_idx, f, indent=4)
        logger.info("Saved class indices to " + str(indices_path) + ": " + str(self.class_to_idx))

    def train(self):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config.params_learning_rate,
            momentum=0.9
        )

        self.model.to(self.device)
        epochs = self.config.params_epochs
        patience = self.config.params_patience
        early_stopping = self.config.params_early_stopping

        best_val_loss = float("inf")
        patience_counter = 0
        history = []

        for epoch in range(epochs):
            # train
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            train_loss = running_loss / total
            train_acc = correct / total

            # validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for images, labels in self.val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            val_loss = val_loss / val_total
            val_acc = val_correct / val_total

            acc = accuracy_score(all_labels, all_preds)
            prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
            rec = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
            f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
            cm = confusion_matrix(all_labels, all_preds)

            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "confusion_matrix": cm.tolist()
            })

            logger.info(
                "Epoch " + str(epoch + 1) + "/" + str(epochs) + " - "
                + "loss: " + f"{train_loss:.4f}" + " acc: " + f"{train_acc:.4f}" + " - "
                + "val_loss: " + f"{val_loss:.4f}" + " val_acc: " + f"{val_acc:.4f}"
            )

            # early stopping
            if early_stopping:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    logger.info("Early stopping patience: " + str(patience_counter) + "/" + str(patience))
                    if patience_counter >= patience:
                        logger.info("Early stopping triggered at epoch " + str(epoch + 1))
                        break

        # save model
        torch.save(self.model, self.config.trained_model_path)
        logger.info("Saved trained model to " + str(self.config.trained_model_path))

        # save history
        history_path = Path(self.config.trained_model_path).with_suffix(".json")
        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)
        logger.info("Saved training history to " + str(history_path))

        # save results to results folder
        model_name = self.config.params_model
        figures_dir = Path(self.config.figures_dir)
        metrics_dir = Path(self.config.metrics_path).parent
        metrics_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        final = history[-1]
        result_metrics = {
            "model": model_name,
            "epochs_trained": len(history),
            "final_train_loss": final["train_loss"],
            "final_train_acc": final["train_acc"],
            "final_val_loss": final["val_loss"],
            "final_val_acc": final["val_acc"],
            "final_precision": final["precision"],
            "final_recall": final["recall"],
            "final_f1": final["f1"],
        }
        result_path = metrics_dir / f"{model_name}_metrics.json"
        with open(result_path, "w") as f:
            json.dump(result_metrics, f, indent=4)
        logger.info("Saved training metrics to " + str(result_path))

        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        val_loss = [h["val_loss"] for h in history]
        train_acc = [h["train_acc"] for h in history]
        val_acc = [h["val_acc"] for h in history]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(epochs, train_loss, label="train loss")
        axes[0].plot(epochs, val_loss, label="val loss")
        axes[0].set_title(f"{model_name} - Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(epochs, train_acc, label="train acc")
        axes[1].plot(epochs, val_acc, label="val acc")
        axes[1].set_title(f"{model_name} - Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = figures_dir / f"{model_name}_training_history.png"
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        logger.info("Saved training plot to " + str(plot_path))

        self.history = history
