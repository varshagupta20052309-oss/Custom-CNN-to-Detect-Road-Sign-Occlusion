from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from road_sign.class_names import CLASS_NAMES
from road_sign.data import (
    IMAGE_SIZE,
    PairedSignDataset,
    load_test_records,
    load_training_records,
    prepare_data,
    split_by_track,
)
from road_sign.evaluate import evaluate_model, save_training_curves
from road_sign.model import MultiTaskCNN


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _run_epoch(
    model: MultiTaskCNN,
    loader: DataLoader,
    device: torch.device,
    class_loss: nn.Module,
    occlusion_loss: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    seen = 0
    correct_clean = [0, 0]
    with torch.set_grad_enabled(training):
        for images, labels, occlusion_labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            occlusion_labels = occlusion_labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            class_logits, occlusion_logits = model(images)
            loss = class_loss(class_logits, labels) + occlusion_loss(
                occlusion_logits, occlusion_labels
            )
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            seen += batch_size
            class_correct = class_logits.argmax(dim=1).eq(labels)
            for target in (0, 1):
                mask = occlusion_labels.eq(target)
                correct_clean[target] += (class_correct & mask).sum().item()
    clean_count = len(loader.dataset) // 2
    return (
        total_loss / max(seen, 1),
        correct_clean[0] / max(clean_count, 1),
        correct_clean[1] / max(clean_count, 1),
    )


def train(args: argparse.Namespace) -> Path:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    _seed_everything(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}; seed={args.seed}")

    training_root, test_root, ground_truth = prepare_data(args.data_dir)
    training_records, validation_records = split_by_track(
        load_training_records(training_root), seed=args.seed
    )
    test_records = load_test_records(test_root, ground_truth)
    train_dataset = PairedSignDataset(training_records, training=True, seed=args.seed)
    validation_dataset = PairedSignDataset(validation_records, seed=args.seed)
    test_dataset = PairedSignDataset(test_records, seed=args.seed + 1)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": _worker_seed,
        "persistent_workers": args.workers > 0,
    }
    generator = torch.Generator().manual_seed(args.seed)
    training_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_options
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

    model = MultiTaskCNN(num_classes=len(CLASS_NAMES)).to(device)
    class_loss = nn.CrossEntropyLoss()
    occlusion_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "validation_loss": [],
        "validation_clean_accuracy": [],
        "validation_occluded_accuracy": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "gtsrb_multitask.pt"
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        train_loss, _, _ = _run_epoch(
            model, training_loader, device, class_loss, occlusion_loss, optimizer
        )
        validation_loss, clean_accuracy, occluded_accuracy = _run_epoch(
            model, validation_loader, device, class_loss, occlusion_loss
        )
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["validation_clean_accuracy"].append(clean_accuracy)
        history["validation_occluded_accuracy"].append(occluded_accuracy)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={validation_loss:.4f} "
            f"val_clean_acc={clean_accuracy:.4f} val_occluded_acc={occluded_accuracy:.4f} "
            f"({time.monotonic() - started:.1f}s)",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "num_classes": len(CLASS_NAMES),
                    "class_names": list(CLASS_NAMES),
                    "image_size": IMAGE_SIZE,
                    "seed": args.seed,
                    "epoch": epoch,
                    "validation_loss": best_loss,
                },
                temporary,
            )
            temporary.replace(checkpoint_path)

    (args.output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    save_training_curves(history, args.output_dir / "training_curves.png")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    evaluate_model(model, test_loader, device, args.output_dir)
    print(f"\nBest model saved to {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GTSRB multi-task CNN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
