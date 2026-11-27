# Brain Tumor Detection using Convolutional Neural Networks

Binary classifier (tumor / no tumor) for brain MRI slices, built with TensorFlow/Keras and served through a Flask web app where you upload an image and get a prediction.

> **Educational project only. Not a medical device and not a diagnosis.**

**Stack:** Python · TensorFlow/Keras · Flask · scikit-learn · Pillow · pytest

## Results

Dataset: [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) (253 images: 155 tumor, 98 no tumor). Stratified split of the original images: 177 train / 38 validation / 38 test (seed 42).

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| no_tumor | 0.82 | 0.60 | 0.69 | 15 |
| tumor | 0.78 | 0.91 | 0.84 | 23 |

**Test accuracy: 78.9%** (30 of 38). Confusion matrix `[[TN, FP], [FN, TP]]` = `[[9, 6], [2, 21]]`. Exact values are in `models/metrics.json`.

**Read this number with care.** The dataset is small and the test set has only 38 images, so one image changes accuracy by about 2.6 points and the uncertainty is roughly ±13 points. The model catches most tumors (91% recall) but misclassifies 6 of 15 healthy scans. These results are not clinical evidence.

## Approach

- **Model:** 4 convolutional blocks (16-32-64-128 filters, BatchNorm, MaxPool), dropout, dense head with a sigmoid output.
- **Augmentation:** random flip, rotation and zoom applied inside the model, only during training.
- **No data leakage:** the original images are split first, so augmented copies of a test image can never appear in training.
- **Class imbalance:** handled with class weights.
- **Training:** Adam, early stopping on validation accuracy (with a warm-up period), learning-rate reduction on plateau.

## Quick start

1. Download the dataset (see `data/README.md`) into `data/raw/yes` and `data/raw/no`.
2. Install and train:

```bash
pip install -r requirements.txt
python train.py              # train + evaluate on the held-out test set
python train.py --cv 5       # optionally add 5-fold cross-validation (slow on CPU)
python app.py                # open http://127.0.0.1:5000
```

API:

```bash
curl -X POST http://127.0.0.1:5000/predict -F "image=@scan.jpg"
```

The app accepts JPG/PNG files up to 8 MB and returns the label and tumor probability.

## Tests

```bash
pytest -q
```

## Project structure

```
app.py          Flask app and /predict endpoint
train.py        Training and evaluation script
model.py        CNN architecture
common.py       Shared constants and image loading
templates/      Web UI
data/           Dataset instructions (images are not included)
tests/          Unit tests
models/         Saved model (git-ignored) and metrics.json
```

## Limitations

- Small dataset; results vary with the random split.
- Slice-level classification only, with no tumor localization or segmentation.
- Images may come from the same patients across splits, which can inflate results.
- Not validated on any external data.
