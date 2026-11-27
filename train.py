"""Train and evaluate the brain tumor CNN.

Expected layout:  data/raw/yes/*.jpg  (tumor)   data/raw/no/*.jpg  (no tumor)

    python train.py                # 70/15/15 stratified split
    python train.py --cv 5         # also report 5-fold cross-validation accuracy
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorflow import keras

from common import METRICS_PATH, MODEL_PATH, load_image
from model import build_model

EXTS = {".jpg", ".jpeg", ".png"}


def load_dataset(root: Path):
    X, y = [], []
    for label, folder in enumerate(["no", "yes"]):
        for p in sorted((root / folder).iterdir()):
            if p.suffix.lower() in EXTS:
                X.append(load_image(p))
                y.append(label)
    return np.stack(X), np.array(y)


def fit(model, X_tr, y_tr, X_va, y_va, epochs):
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=15, start_from_epoch=25, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)]
    weights = {0: len(y_tr) / (2 * (y_tr == 0).sum()), 1: len(y_tr) / (2 * (y_tr == 1).sum())}
    return model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=epochs, batch_size=16,
                     class_weight=weights, callbacks=cb, verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=0, help="number of CV folds (0 = skip)")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); tf.random.set_seed(a.seed)
    X, y = load_dataset(Path(a.data))
    print(f"Loaded {len(y)} images  (tumor={int(y.sum())}, no_tumor={int((y == 0).sum())})")

    # Split the ORIGINAL images first; augmentation happens in-model on training batches only,
    # so no augmented copy of a test image can leak into training.
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=a.seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.15 / 0.85, stratify=y_tmp, random_state=a.seed)
    print(f"train={len(y_tr)} val={len(y_va)} test={len(y_te)}")

    model = build_model(a.seed)
    fit(model, X_tr, y_tr, X_va, y_va, a.epochs)
    prob = model.predict(X_te, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    acc = float((pred == y_te).mean())
    print(classification_report(y_te, pred, target_names=["no_tumor", "tumor"], zero_division=0))
    cm = confusion_matrix(y_te, pred).tolist()
    print("Confusion matrix [[TN, FP], [FN, TP]]:", cm)
    print(f"Test accuracy: {acc:.4f} on {len(y_te)} images")

    metrics = {"test_accuracy": round(acc, 4), "n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te),
               "confusion_matrix": cm, "seed": a.seed}

    if a.cv:
        accs = []
        for i, (tr, te) in enumerate(StratifiedKFold(a.cv, shuffle=True, random_state=a.seed).split(X, y)):
            tr_i, va_i = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=a.seed)
            m = build_model(a.seed)
            fit(m, X[tr_i], y[tr_i], X[va_i], y[va_i], a.epochs)
            fold_acc = float(((m.predict(X[te], verbose=0).ravel() >= 0.5).astype(int) == y[te]).mean())
            accs.append(fold_acc); print(f"fold {i + 1}: {fold_acc:.4f}")
        metrics["cv_folds"] = a.cv
        metrics["cv_accuracy_mean"] = round(float(np.mean(accs)), 4)
        metrics["cv_accuracy_std"] = round(float(np.std(accs)), 4)
        print(f"{a.cv}-fold CV accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
