"""
Kidney Disease Classification - Research Experiments
====================================================
Trains and compares VGG16, ResNet50, and a Custom CNN on kidney CT scans.
Runs ablation studies: augmentation on/off, frozen vs unfrozen, multiple learning rates.
Saves: trained models, training-history plots, and a comparison results table.
Output: research/results/
"""

import os
import json
import itertools
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]  # project root
DATA_DIR = BASE_DIR / "artifacts" / "data_ingestion" / "kidney_db"
RESULTS_DIR = BASE_DIR / "research" / "results"
MODELS_DIR = BASE_DIR / "artifacts" / "experiments"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
CLASSES = 2
EPOCHS = 10
PATIENCE = 3

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data generators (same split for every experiment -> fair comparison)
# ---------------------------------------------------------------------------

def make_generators(augmentation: bool = True, val_split: float = 0.20):
    """Return train & validation generators. Same seed -> same split each call."""
    datagen_kwargs = dict(rescale=1.0 / 255, validation_split=val_split)
    flow_kwargs = dict(
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        interpolation="bilinear",
        seed=42,
    )

    if augmentation:
        train_datagen = ImageDataGenerator(
            rotation_range=40,
            horizontal_flip=True,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            **datagen_kwargs,
        )
    else:
        train_datagen = ImageDataGenerator(**datagen_kwargs)

    valid_datagen = ImageDataGenerator(**datagen_kwargs)

    train_gen = train_datagen.flow_from_directory(
        directory=str(DATA_DIR),
        subset="training",
        shuffle=True,
        **flow_kwargs,
    )
    valid_gen = valid_datagen.flow_from_directory(
        directory=str(DATA_DIR),
        subset="validation",
        shuffle=False,
        **flow_kwargs,
    )
    return train_gen, valid_gen


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_vgg16(learning_rate: float, freeze_all: bool = True, unfreeze_from: int | None = None):
    base = VGG16(
        input_shape=(*IMAGE_SIZE, 3),
        weights="imagenet",
        include_top=False,
    )
    if freeze_all:
        base.trainable = False
    elif unfreeze_from is not None:
        for layer in base.layers[:unfreeze_from]:
            layer.trainable = False
        for layer in base.layers[unfreeze_from:]:
            layer.trainable = True

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(CLASSES, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=SGD(learning_rate=learning_rate, momentum=0.9),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_resnet50(learning_rate: float, freeze_all: bool = True, unfreeze_from: int | None = None):
    base = ResNet50(
        input_shape=(*IMAGE_SIZE, 3),
        weights="imagenet",
        include_top=False,
    )
    if freeze_all:
        base.trainable = False
    elif unfreeze_from is not None:
        for layer in base.layers[:unfreeze_from]:
            layer.trainable = False
        for layer in base.layers[unfreeze_from:]:
            layer.trainable = True

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(CLASSES, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=SGD(learning_rate=learning_rate, momentum=0.9),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_custom_cnn(learning_rate: float):
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(CLASSES, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Training helper
# ---------------------------------------------------------------------------

def train_model(model, train_gen, valid_gen, epochs: int, tag: str):
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
        ModelCheckpoint(
            filepath=str(MODELS_DIR / f"best_{tag}.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    return history


def save_history_plot(history, tag: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="train acc")
    axes[0].plot(history.history["val_accuracy"], label="val acc")
    axes[0].set_title(f"{tag} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="train loss")
    axes[1].plot(history.history["val_loss"], label="val loss")
    axes[1].set_title(f"{tag} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = RESULTS_DIR / f"{tag}_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    return str(plot_path)


def evaluate_model(model, valid_gen):
    loss, acc = model.evaluate(valid_gen, verbose=0)
    return float(loss), float(acc)


# ---------------------------------------------------------------------------
# Experiment 1: Model comparison (VGG16 vs ResNet50 vs Custom CNN)
# ---------------------------------------------------------------------------

def experiment_model_comparison():
    print("=" * 60)
    print("EXPERIMENT 1: Model Comparison")
    print("=" * 60)

    train_gen, valid_gen = make_generators(augmentation=True)
    print(f"Train samples: {train_gen.samples}, Val samples: {valid_gen.samples}")
    print(f"Class indices: {train_gen.class_indices}")

    configs = [
        ("VGG16_frozen", build_vgg16, {"learning_rate": 0.01, "freeze_all": True}),
        ("VGG16_unfrozen", build_vgg16, {"learning_rate": 0.001, "freeze_all": False, "unfreeze_from": None}),
        ("ResNet50_frozen", build_resnet50, {"learning_rate": 0.01, "freeze_all": True}),
        ("ResNet50_unfrozen", build_resnet50, {"learning_rate": 0.001, "freeze_all": False, "unfreeze_from": None}),
        ("Custom_CNN", build_custom_cnn, {"learning_rate": 0.001}),
    ]

    results = []
    for tag, builder, kwargs in configs:
        print(f"\n>>> Training {tag} ...")
        model = builder(**kwargs)
        history = train_model(model, train_gen, valid_gen, EPOCHS, tag)
        loss, acc = evaluate_model(model, valid_gen)

        plot_path = save_history_plot(history, tag)
        model_path = MODELS_DIR / f"{tag}.keras"
        model.save(str(model_path))

        results.append(
            {
                "experiment": "model_comparison",
                "model": tag,
                "augmentation": True,
                "frozen_base": kwargs.get("freeze_all", "n/a"),
                "learning_rate": kwargs.get("learning_rate"),
                "epochs_trained": len(history.history["loss"]),
                "val_loss": loss,
                "val_accuracy": acc,
                "plot": plot_path,
                "model_path": str(model_path),
            }
        )
        print(f"{tag}: val_loss={loss:.4f} val_accuracy={acc:.4f}")

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Ablation studies
# ---------------------------------------------------------------------------

def experiment_ablation():
    print("=" * 60)
    print("EXPERIMENT 2: Ablation Studies")
    print("=" * 60)

    # Grid: augmentation [True, False] x frozen [True, False] x lr [0.01, 0.001, 0.0001]
    lrs = [0.01, 0.001, 0.0001]
    results = []

    for aug, frozen, lr in itertools.product([True, False], [True, False], lrs):
        tag = f"ablation_aug{aug}_frozen{frozen}_lr{lr}"
        print(f"\n>>> Training {tag} ...")

        train_gen, valid_gen = make_generators(augmentation=aug)
        model = build_vgg16(learning_rate=lr, freeze_all=frozen)
        history = train_model(model, train_gen, valid_gen, EPOCHS, tag)
        loss, acc = evaluate_model(model, valid_gen)

        plot_path = save_history_plot(history, tag)
        model_path = MODELS_DIR / f"{tag}.keras"
        model.save(str(model_path))

        results.append(
            {
                "experiment": "ablation",
                "model": "VGG16",
                "augmentation": aug,
                "frozen_base": frozen,
                "learning_rate": lr,
                "epochs_trained": len(history.history["loss"]),
                "val_loss": loss,
                "val_accuracy": acc,
                "plot": plot_path,
                "model_path": str(model_path),
            }
        )
        print(f"{tag}: val_loss={loss:.4f} val_accuracy={acc:.4f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not DATA_DIR.exists():
        print(f"ERROR: Data directory not found: {DATA_DIR}")
        print("Download & extract the kidney CT scan dataset first, then re-run.")
        return

    all_results = []
    all_results.extend(experiment_model_comparison())
    all_results.extend(experiment_ablation())

    # Save results table
    results_path = RESULTS_DIR / "experiment_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(
        f"{'Experiment':<18} {'Model':<14} {'Aug':<5} {'Frozen':<7} {'LR':<8} "
        f"{'ValLoss':<9} {'ValAcc':<9}"
    )
    print("-" * 70)
    for r in all_results:
        print(
            f"{r['experiment']:<18} {r['model']:<14} {str(r['augmentation']):<5} "
            f"{str(r['frozen_base']):<7} {str(r['learning_rate']):<8} "
            f"{r['val_loss']:<9.4f} {r['val_accuracy']:<9.4f}"
        )

    best = min(all_results, key=lambda x: x["val_loss"])
    print("-" * 70)
    print(f"Best model: {best['model']} ({best['experiment']}) -> "
          f"val_loss={best['val_loss']:.4f}, val_accuracy={best['val_accuracy']:.4f}")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Models saved to:  {MODELS_DIR}")


if __name__ == "__main__":
    main()
