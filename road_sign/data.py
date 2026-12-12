from __future__ import annotations

import argparse
import csv
import math
import random
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset

IMAGE_SIZE = 48
GTSRB_ARCHIVE = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370"
)
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": "Final_Training/Images",
    "GTSRB_Final_Test_Images.zip": "Final_Test/Images",
    "GTSRB_Final_Test_GT.zip": "GT-final_test.csv",
}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int
    track: str


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {destination.name} ...", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0"))
            received = 0
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                received += len(chunk)
                if total:
                    print(f"\r  {received * 100 // total:3d}%", end="", flush=True)
        if total:
            print()
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            path = (destination / member.filename).resolve()
            if root not in path.parents and path != root:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symbolic link in dataset archive: {member.filename}")
        archive.extractall(destination)


def _extract_if_needed(data_dir: Path, archive_name: str, expected: str) -> None:
    extracted = list((data_dir / "raw").rglob(expected))
    if extracted and (expected != "Images" or any(p.is_dir() for p in extracted)):
        if expected != "Images" or any(
            (p / "00000.ppm").exists() for p in extracted if p.is_dir()
        ):
            return

    archive_path = data_dir / "downloads" / archive_name
    if not archive_path.exists():
        _download(f"{GTSRB_ARCHIVE}/{archive_name}", archive_path)
    try:
        _safe_extract(archive_path, data_dir / "raw")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{archive_path} is not a valid ZIP archive") from exc
    archive_path.unlink()
    if not list((data_dir / "raw").rglob(expected)):
        raise FileNotFoundError(f"{archive_name} did not contain the expected {expected}")


def prepare_data(data_dir: Path) -> tuple[Path, Path, Path]:
    """Download and unpack official, labeled GTSRB training and test archives."""
    data_dir = data_dir.expanduser().resolve()
    for archive_name, expected in ARCHIVES.items():
        _extract_if_needed(data_dir, archive_name, expected)

    raw = data_dir / "raw"
    train_roots = list(raw.rglob("Final_Training/Images"))
    test_roots = list(raw.rglob("Final_Test/Images"))
    ground_truth = list(raw.rglob("GT-final_test.csv"))
    if not train_roots or not test_roots or not ground_truth:
        raise FileNotFoundError("GTSRB archives were extracted, but required files are missing.")
    return train_roots[0], test_roots[0], ground_truth[0]


def load_training_records(training_root: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for class_dir in sorted(p for p in training_root.iterdir() if p.is_dir()):
        class_id = int(class_dir.name)
        annotation = class_dir / f"GT-{class_id:05d}.csv"
        with annotation.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file, delimiter=";"):
                filename = row["Filename"].strip()
                track_id = Path(filename).stem.split("_", maxsplit=1)[0]
                records.append(ImageRecord(class_dir / filename, class_id, f"{class_id}:{track_id}"))
    if not records:
        raise ValueError(f"No annotated training images found in {training_root}")
    return records


def split_by_track(
    records: list[ImageRecord], seed: int = 42, validation_fraction: float = 0.15
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Stratify by class while keeping every physical sign track in one split."""
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    tracks_by_class: dict[int, dict[str, list[ImageRecord]]] = {}
    for record in records:
        tracks_by_class.setdefault(record.label, {}).setdefault(record.track, []).append(record)

    training: list[ImageRecord] = []
    validation: list[ImageRecord] = []
    for class_id, tracks in sorted(tracks_by_class.items()):
        track_ids = list(tracks)
        random.Random(seed + class_id).shuffle(track_ids)
        validation_count = max(1, round(len(track_ids) * validation_fraction))
        if validation_count >= len(track_ids):
            raise ValueError(f"Class {class_id} needs at least two tracks for a leakage-free split.")
        held_out = set(track_ids[:validation_count])
        for track_id, images in tracks.items():
            (validation if track_id in held_out else training).extend(images)
    return training, validation


def load_test_records(test_root: Path, ground_truth_csv: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    with ground_truth_csv.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file, delimiter=";"):
            filename = row["Filename"].strip()
            records.append(ImageRecord(test_root / filename, int(row["ClassId"]), filename))
    if not records or any(not record.path.is_file() for record in records):
        raise FileNotFoundError("The labeled GTSRB test set is empty or some images are missing.")
    return records


def _leaf_overlay(image: Image.Image, draw: ImageDraw.ImageDraw, rng: random.Random) -> None:
    width, height = image.size
    color_pairs = ((48, 105, 46), (75, 125, 45), (111, 130, 57), (130, 85, 38))
    for _ in range(rng.randint(2, 5)):
        x, y = rng.randint(0, width - 1), rng.randint(0, height - 1)
        length = rng.randint(max(7, width // 5), max(8, width // 2))
        angle = rng.uniform(0, 2 * math.pi)
        dx, dy = math.cos(angle) * length / 2, math.sin(angle) * length / 2
        nx, ny = -math.sin(angle) * length / 5, math.cos(angle) * length / 5
        points = [
            (x - dx, y - dy),
            (x - dx * 0.45 + nx, y - dy * 0.45 + ny),
            (x + dx, y + dy),
            (x + dx * 0.45 - nx, y + dy * 0.45 - ny),
        ]
        color = rng.choice(color_pairs)
        draw.polygon(points, fill=(*color, rng.randint(155, 225)))
        draw.line((x - dx, y - dy, x + dx, y + dy), fill=(187, 172, 103, 210), width=1)


def _mud_overlay(image: Image.Image, draw: ImageDraw.ImageDraw, rng: random.Random) -> None:
    width, height = image.size
    for _ in range(rng.randint(1, 3)):
        cx, cy = rng.randint(0, width - 1), rng.randint(0, height - 1)
        rx, ry = rng.randint(max(5, width // 7), max(6, width // 3)), rng.randint(max(5, height // 7), max(6, height // 3))  # type: ignore[attr-defined]
        points = []
        for i in range(12):
            angle = 2 * math.pi * i / 12
            scale = rng.uniform(0.65, 1.15)
            points.append((cx + math.cos(angle) * rx * scale, cy + math.sin(angle) * ry * scale))
        shade = rng.choice(((74, 48, 28), (102, 67, 37), (126, 91, 56)))
        draw.polygon(points, fill=(*shade, rng.randint(180, 238)))


def _graffiti_overlay(image: Image.Image, draw: ImageDraw.ImageDraw, rng: random.Random) -> None:
    width, height = image.size
    colors = ((24, 21, 28), (222, 42, 40), (27, 74, 206), (239, 191, 23))
    for _ in range(rng.randint(2, 5)):
        start = (rng.randint(0, width - 1), rng.randint(0, height - 1))
        points = [start]
        for _ in range(rng.randint(2, 4)):
            points.append((rng.randint(0, width - 1), rng.randint(0, height - 1)))
        draw.line(
            points,
            fill=(*rng.choice(colors), rng.randint(150, 220)),
            width=rng.randint(2, max(3, width // 9)),
        )


OCCLUSION_TYPES: dict[
    str, Callable[[Image.Image, ImageDraw.ImageDraw, random.Random], None]
] = {
    "leaves": _leaf_overlay,
    "mud": _mud_overlay,
    "graffiti": _graffiti_overlay,
}


def apply_synthetic_occlusion(
    image: Image.Image, rng: random.Random | None = None
) -> Image.Image:
    rng = rng or random.Random()
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    kind = rng.choice(tuple(OCCLUSION_TYPES))
    OCCLUSION_TYPES[kind](image, draw, rng)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


class PairedSignDataset(Dataset[tuple[torch.Tensor, int, float]]):
    """Each image appears once clean and once with a synthetic occlusion."""

    def __init__(
        self,
        records: list[ImageRecord],
        training: bool = False,
        seed: int = 42,
    ) -> None:
        if not records:
            raise ValueError("Cannot create a dataset from an empty image list.")
        self.records = records
        self.training = training
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records) * 2

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float]:
        record = self.records[index // 2]
        is_occluded = index % 2 == 1
        with Image.open(record.path) as source:
            image = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
        rng = (
            random.Random(random.getrandbits(64))
            if self.training
            else random.Random(self.seed + index)
        )
        if self.training:
            if rng.random() < 0.5:
                image = image.rotate(rng.uniform(-12, 12), resample=Image.Resampling.BILINEAR)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
        if is_occluded:
            image = apply_synthetic_occlusion(image, rng)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy()
        tensor = torch.from_numpy(array).div_(127.5).sub_(1.0)
        return tensor, record.label, float(is_occluded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the official GTSRB dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    training_root, test_root, ground_truth = prepare_data(args.data_dir)
    train, validation = split_by_track(load_training_records(training_root))
    test = load_test_records(test_root, ground_truth)
    print(f"Prepared {len(train):,} training and {len(validation):,} validation images.")
    print(f"Prepared {len(test):,} official held-out test images.")


if __name__ == "__main__":
    main()
