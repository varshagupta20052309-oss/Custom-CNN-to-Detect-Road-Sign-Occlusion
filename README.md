# Custom CNN for Traffic-Sign Occlusion Detection

A reproducible, multi-task PyTorch application that classifies all 43 GTSRB
traffic-sign categories and predicts whether an image is occluded. The project
downloads the official GTSRB images and labels, creates synthetic leaf, mud,
and graffiti overlays, trains both prediction heads, evaluates on the official
labeled test set, and includes a Streamlit upload demo.

## Setup

Python 3.10 or later is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The official dataset is about 370 MB before extraction. It is downloaded
automatically on the first run; extracted files are kept under the ignored
`data/` directory.

## Train and evaluate

```bash
python -m road_sign.train
```

The default run uses 2 epochs, seed 42, and a batch size of 128. Training runs
on CUDA when available and otherwise on CPU. Increase the epoch count for
additional training. To customize it:

```bash
python -m road_sign.train --epochs 20 --batch-size 64 --seed 123
python -m road_sign.train --help
```

Training images are divided into training and validation sets by physical sign
track (not by individual frame), preventing views of the same sign from
crossing the split. The official GTSRB test set and its class labels are held
out for final evaluation. Each source image produces one clean and one
synthetically occluded training example; the occlusion head is trained with
binary cross-entropy and the sign head with cross-entropy.

The best checkpoint and evaluation outputs are saved under `artifacts/`:

- `gtsrb_multitask.pt` — trained dual-output model
- `metrics.json` — clean/occluded sign accuracy and occlusion precision,
  recall, and F1
- `training_curves.png` — training/validation loss and validation accuracy
- `sign_confusion_clean.png`, `sign_confusion_occluded.png` — 43-class
  confusion matrices
- `occlusion_confusion.png` — binary occlusion confusion matrix
- `test_comparison.png` — comparison of test metrics

The model file is generated locally and excluded from Git; rerun training to
recreate it.

## Run the image-upload demo

After training:

```bash
streamlit run road_sign/app.py
```

Upload a JPG, PNG, or PPM image. The app displays the predicted GTSRB sign,
classification confidence, occlusion probability, and a clear occluded/not
occluded result. It reports an actionable error if the checkpoint has not
been trained yet.

## Dataset preparation and tests

To download/unpack the data and inspect the leakage-free split without
training:

```bash
python -m road_sign.data
```

Run the focused unit tests with:

```bash
python -m unittest discover -s tests -v
```

The dataset is the [German Traffic Sign Recognition Benchmark (GTSRB)](
https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
), made available by the benchmark authors. Synthetic overlays are procedural
training/evaluation augmentations; real-world occlusion performance should be
validated on separately labeled, naturally occluded road-sign images before
deployment.
