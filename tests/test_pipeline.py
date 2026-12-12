from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from road_sign.data import (
    ImageRecord,
    PairedSignDataset,
    apply_synthetic_occlusion,
    split_by_track,
)
from road_sign.evaluate import evaluate_model
from road_sign.model import MultiTaskCNN


class DatasetTests(unittest.TestCase):
    def test_split_keeps_tracks_disjoint_and_classes_present(self) -> None:
        records = [
            ImageRecord(Path(f"{class_id}-{track}-{image}.ppm"), class_id, f"{class_id}:{track}")
            for class_id in range(3)
            for track in range(10)
            for image in range(4)
        ]
        train, validation = split_by_track(records, seed=7)
        train_tracks = {record.track for record in train}
        validation_tracks = {record.track for record in validation}
        self.assertFalse(train_tracks & validation_tracks)
        self.assertEqual({0, 1, 2}, {record.label for record in train})
        self.assertEqual({0, 1, 2}, {record.label for record in validation})

    def test_paired_dataset_labels_clean_and_occluded_views(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sign.png"
            Image.new("RGB", (36, 28), (180, 180, 180)).save(path)
            dataset = PairedSignDataset([ImageRecord(path, 4, "track-1")], seed=2)
            clean, clean_label, clean_occlusion = dataset[0]
            covered, covered_label, covered_occlusion = dataset[1]
            self.assertEqual((clean_label, covered_label), (4, 4))
            self.assertEqual((clean_occlusion, covered_occlusion), (0.0, 1.0))
            self.assertEqual(tuple(clean.shape), (3, 48, 48))
            self.assertEqual(tuple(covered.shape), (3, 48, 48))

    def test_occlusion_generation_is_repeatable_with_a_seeded_rng(self) -> None:
        image = Image.new("RGB", (48, 48), "white")
        first = apply_synthetic_occlusion(image, random.Random(13))
        second = apply_synthetic_occlusion(image, random.Random(13))
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertNotEqual(first.tobytes(), image.tobytes())


class ModelTests(unittest.TestCase):
    def test_model_returns_sign_logits_and_one_occlusion_logit(self) -> None:
        model = MultiTaskCNN()
        sign_logits, occlusion_logits = model(torch.zeros(2, 3, 48, 48))
        self.assertEqual(tuple(sign_logits.shape), (2, 43))
        self.assertEqual(tuple(occlusion_logits.shape), (2,))

    def test_evaluation_writes_metrics_and_confusion_matrices(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sign.png"
            Image.new("RGB", (36, 28), (180, 180, 180)).save(path)
            dataset = PairedSignDataset([ImageRecord(path, 4, "track-1")], seed=2)
            metrics = evaluate_model(
                MultiTaskCNN(),
                DataLoader(dataset, batch_size=2),
                torch.device("cpu"),
                Path(temporary) / "results",
            )
            self.assertEqual(
                set(metrics),
                {
                    "test_sign_accuracy_clean",
                    "test_sign_accuracy_occluded",
                    "occlusion_precision",
                    "occlusion_recall",
                    "occlusion_f1",
                },
            )
            for name in (
                "metrics.json",
                "sign_confusion_clean.png",
                "sign_confusion_occluded.png",
                "occlusion_confusion.png",
                "test_comparison.png",
            ):
                self.assertTrue((Path(temporary) / "results" / name).is_file())


if __name__ == "__main__":
    unittest.main()
