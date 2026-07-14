"""
train.py — Train the MLP classifier on the collected landmark dataset.

Usage
-----
From the project root:

    venv\\Scripts\\python.exe src\\train.py

What it does
------------
1. Loads data/landmarks.csv.
2. Normalises features (they were already normalised at collection time,
   but this step also validates the data shape).
3. Splits into 80 % train / 20 % validation.
4. Trains a small MLP (defined in model.py) for a configurable number
   of epochs using the Adam optimiser and cross-entropy loss.
5. Prints per-epoch train/val accuracy.
6. Saves the best model checkpoint to models/classifier.pt.
7. Saves training logs to results/training_log.txt.
8. Saves a confusion-matrix plot to results/confusion_matrix.png.

Requirements
------------
You must have run collect_data.py first and have at least a few samples
per letter.  The more balanced and plentiful the data, the better the
accuracy.
"""

import os
import sys
from pathlib import Path

# Allow importing sibling modules
sys.path.insert(0, str(Path(__file__).parent))

import csv
import time

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import SignClassifier
from preprocessing import LABELS, NUM_CLASSES, FEATURE_DIM, index_to_label

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
CSV_PATH   = ROOT / "data" / "landmarks.csv"
MODEL_PATH = ROOT / "models" / "classifier.pt"
LOG_PATH   = ROOT / "results" / "training_log.txt"
CM_PATH    = ROOT / "results" / "confusion_matrix.png"

# ── Hyperparameters ────────────────────────────────────────────────────────────
EPOCHS      = 100
BATCH_SIZE  = 32
LEARNING_RATE = 1e-3
TEST_SIZE   = 0.2   # fraction of data used for validation
RANDOM_SEED = 42


# ── Data loading ───────────────────────────────────────────────────────────────

def load_dataset():
    """Load and return X (features) and y (integer labels)."""
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found.")
        print("Please run collect_data.py first to build a dataset.")
        sys.exit(1)

    X, y = [], []
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [float(row[f"f{i}"]) for i in range(FEATURE_DIM)]
            label_str = row["label"]
            if label_str not in LABELS:
                continue  # skip any unknown labels
            X.append(features)
            y.append(LABELS.index(label_str))

    if len(X) == 0:
        print("ERROR: Dataset is empty. Capture some samples first.")
        sys.exit(1)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(X)} samples across {len(set(y))} classes.")

    # Warn if any class has very few samples
    for i, lbl in enumerate(LABELS):
        count = np.sum(y == i)
        if 0 < count < 10:
            print(f"  WARNING: class '{lbl}' has only {count} sample(s).")

    return X, y


# ── Training loop ──────────────────────────────────────────────────────────────

def train():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # ── Load data ────────────────────────────────────────────────────────────
    X, y = load_dataset()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # Convert to PyTorch tensors
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # ── Build model ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SignClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Reduce LR when val loss plateaus — helps squeeze out extra accuracy
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5, verbose=False
    )

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_acc = 0.0
    MODEL_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.parent.mkdir(exist_ok=True)

    train_accs, val_accs = [], []
    log_lines = []

    print(f"\nTraining for {EPOCHS} epochs …")
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        # -- Training phase --
        model.train()
        correct = total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += len(yb)
        train_acc = correct / total

        # -- Validation phase --
        model.eval()
        val_correct = val_total = 0
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss_sum += criterion(logits, yb).item() * len(yb)
                preds = logits.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total   += len(yb)
        val_acc  = val_correct / val_total
        val_loss = val_loss_sum / val_total

        scheduler.step(val_loss)

        train_accs.append(train_acc)
        val_accs.append(val_acc)

        line = (
            f"Epoch {epoch:4d}/{EPOCHS}  |  "
            f"Train acc: {train_acc:.4f}  |  "
            f"Val acc: {val_acc:.4f}"
        )
        print(line)
        log_lines.append(line)

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                },
                MODEL_PATH,
            )

    elapsed = time.time() - start
    summary = (
        f"\nTraining complete in {elapsed:.1f}s. "
        f"Best val accuracy: {best_val_acc:.4f}"
    )
    print(summary)
    log_lines.append(summary)

    # ── Save training log ────────────────────────────────────────────────────
    with open(LOG_PATH, "w") as f:
        f.write("\n".join(log_lines))
    print(f"Training log saved to {LOG_PATH}")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    # Load the best model for confusion-matrix evaluation
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(yb.numpy())

    # Only show labels that actually appear in the validation set
    present_classes = sorted(set(all_true))
    present_labels  = [LABELS[i] for i in present_classes]

    cm = confusion_matrix(all_true, all_preds, labels=present_classes)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(present_labels)))
    ax.set_yticks(range(len(present_labels)))
    ax.set_xticklabels(present_labels, fontsize=9)
    ax.set_yticklabels(present_labels, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix  (best val acc = {best_val_acc:.2%})")
    plt.colorbar(im, ax=ax)

    # Annotate each cell with its count
    for i in range(len(present_labels)):
        for j in range(len(present_labels)):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=120)
    plt.close()
    print(f"Confusion matrix saved to {CM_PATH}")
    print(f"Model checkpoint saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
