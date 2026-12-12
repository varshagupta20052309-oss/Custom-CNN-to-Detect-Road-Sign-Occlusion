from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

from road_sign.class_names import CLASS_NAMES


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
) -> dict[str, float]:
    model.eval()
    class_targets: list[int] = []
    class_predictions: list[int] = []
    occlusion_targets: list[int] = []
    occlusion_predictions: list[int] = []
    for images, labels, occlusion_labels in loader:
        images = images.to(device, non_blocking=True)
        class_logits, occlusion_logits = model(images)
        class_targets.extend(labels.tolist())
        class_predictions.extend(class_logits.argmax(dim=1).cpu().tolist())
        occlusion_targets.extend(occlusion_labels.to(torch.int64).tolist())
        occlusion_predictions.extend((occlusion_logits.sigmoid() >= 0.5).to(torch.int64).cpu().tolist())

    targets = np.asarray(class_targets)
    predictions = np.asarray(class_predictions)
    occluded = np.asarray(occlusion_targets, dtype=bool)
    occlusion_targets_array = np.asarray(occlusion_targets)
    occlusion_predictions_array = np.asarray(occlusion_predictions)
    metrics = {
        "test_sign_accuracy_clean": float(accuracy_score(targets[~occluded], predictions[~occluded])),
        "test_sign_accuracy_occluded": float(accuracy_score(targets[occluded], predictions[occluded])),
    }
    precision, recall, f1, _ = precision_recall_fscore_support(
        occlusion_targets_array,
        occlusion_predictions_array,
        labels=[1],
        average=None,
        zero_division=0,
    )
    metrics.update(
        {
            "occlusion_precision": float(precision[0]),
            "occlusion_recall": float(recall[0]),
            "occlusion_f1": float(f1[0]),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sign_labels = list(range(len(CLASS_NAMES)))
    for subset, mask in (("clean", ~occluded), ("occluded", occluded)):
        matrix = confusion_matrix(targets[mask], predictions[mask], labels=sign_labels)
        _save_confusion_matrix(
            matrix,
            sign_labels,
            output_dir / f"sign_confusion_{subset}.png",
            f"Traffic sign classification — {subset} test images",
        )
    occlusion_matrix = confusion_matrix(
        occlusion_targets_array, occlusion_predictions_array, labels=[0, 1]
    )
    _save_confusion_matrix(
        occlusion_matrix,
        ["Clear", "Occluded"],
        output_dir / "occlusion_confusion.png",
        "Occlusion detection — held-out test images",
    )
    _save_comparison(metrics, output_dir / "test_comparison.png")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("\nHeld-out test metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    return metrics


def save_training_curves(history: dict[str, list[float]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["validation_loss"], label="Validation")
    axes[0].set(title="Multi-task loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["validation_clean_accuracy"], label="Clean")
    axes[1].plot(epochs, history["validation_occluded_accuracy"], label="Occluded")
    axes[1].set(title="Validation sign accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _save_confusion_matrix(
    matrix: np.ndarray,
    labels: list[int] | list[str],
    destination: Path,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 10) if len(labels) > 2 else (5, 4))
    axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    axis.set(
        title=title,
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    axis.tick_params(axis="both", labelsize=6 if len(labels) > 2 else 9)
    figure.colorbar(axis.images[0], ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _save_comparison(metrics: dict[str, float], destination: Path) -> None:
    values = [
        metrics["test_sign_accuracy_clean"],
        metrics["test_sign_accuracy_occluded"],
        metrics["occlusion_precision"],
        metrics["occlusion_recall"],
        metrics["occlusion_f1"],
    ]
    labels = ["Sign accuracy\n(clean)", "Sign accuracy\n(occluded)", "Occlusion\nprecision", "Occlusion\nrecall", "Occlusion\nF1"]
    figure, axis = plt.subplots(figsize=(9, 4))
    bars = axis.bar(labels, values, color=["#2a9d8f", "#e76f51", "#457b9d", "#457b9d", "#457b9d"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Held-out GTSRB performance")
    axis.bar_label(bars, fmt="%.3f", padding=3)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
