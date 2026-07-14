"""
build_dataset.py — Download the ASL Alphabet image dataset from Kaggle and
extract MediaPipe hand landmarks into data/landmarks.csv.

Usage
-----
1. Set up your Kaggle API key (one time only):
   a. Go to https://www.kaggle.com  →  sign in  →  Settings  →  API
   b. Click "Create New Token"  →  downloads kaggle.json
   c. Move it to:  C:\\Users\\<YourName>\\.kaggle\\kaggle.json
      (The .kaggle folder may need to be created manually.)

2. Run this script from the project root:
       venv\\Scripts\\python.exe src\\build_dataset.py

What it does
------------
  • Downloads the "grassknoted/asl-alphabet" Kaggle dataset (~1 GB).
  • Unzips it into a temporary folder.
  • Iterates over every training image (87,000 images, 29 classes).
  • Runs MediaPipe Hands on each image to extract 21 hand landmarks.
  • Normalises the landmarks using the same function used at inference.
  • Keeps only the 24 static-letter classes that match our label set
    (A–X, excluding J and Z).
  • Writes landmarks to data/landmarks.csv in the format train.py expects.
  • Deletes the raw images afterwards to save disk space (configurable).

Expected output
---------------
  data/landmarks.csv  with ~30,000–50,000 rows
  (not every image will yield a valid hand detection — MediaPipe
   sometimes misses unclear studio hands; that's fine).

Estimated run time
------------------
  ~20–40 minutes on a typical laptop (CPU-only MediaPipe).
  A progress bar shows per-letter progress.

After this script completes, run:
    venv\\Scripts\\python.exe src\\train.py
"""

import csv
import os
import sys
import zipfile
from pathlib import Path

# Allow importing sibling modules
sys.path.insert(0, str(Path(__file__).parent))

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from preprocessing import LABELS, normalize_landmarks

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent
DATA_DIR     = ROOT / "data"
CSV_PATH     = DATA_DIR / "landmarks.csv"
RAW_DIR      = DATA_DIR / "raw_images"     # images land here temporarily
DATASET_ZIP  = DATA_DIR / "asl-alphabet.zip"

# ── Settings ───────────────────────────────────────────────────────────────────
KAGGLE_DATASET   = "grassknoted/asl-alphabet"   # Kaggle dataset identifier
# How many images per letter to process (set to None for all ~3000)
MAX_PER_LETTER   = 300   # 300 × 24 = ~7,200 rows — fast and sufficient
DELETE_RAW       = True  # delete images after extraction to save ~1 GB

# ── MediaPipe ──────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands


def check_kaggle_credentials():
    """Verify kaggle.json exists and is readable."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("=" * 65)
        print("Kaggle API key not found.")
        print()
        print("To set it up (takes ~2 minutes):")
        print("  1. Go to https://www.kaggle.com → sign in → Settings → API")
        print("  2. Click 'Create New Token'  →  downloads kaggle.json")
        print(f"  3. Move the file to:  {kaggle_json}")
        print("     (create the .kaggle folder if it doesn't exist)")
        print("  4. Re-run this script.")
        print("=" * 65)
        sys.exit(1)
    print(f"Kaggle credentials found at {kaggle_json}")


def download_dataset():
    """Download and unzip the Kaggle dataset."""
    DATA_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)

    # Use the kaggle Python API (installed alongside the CLI)
    import kaggle  # noqa: PLC0415 — import here so the error message above shows first

    print(f"\nDownloading dataset '{KAGGLE_DATASET}' …")
    print("This is ~1 GB and may take several minutes depending on your connection.")

    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        KAGGLE_DATASET,
        path=str(DATA_DIR),
        unzip=False,
        quiet=False,
    )

    # Find the downloaded zip (kaggle names it after the dataset slug)
    zips = list(DATA_DIR.glob("*.zip"))
    if not zips:
        print("ERROR: No zip file found after download. Check kaggle output above.")
        sys.exit(1)
    zip_path = zips[0]
    print(f"\nUnzipping {zip_path} → {RAW_DIR} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    zip_path.unlink()  # delete the zip to save space
    print("Unzip complete.")


def find_train_dir() -> Path:
    """Locate the 'asl_alphabet_train' folder inside RAW_DIR."""
    # The dataset unzips to  raw_images/asl_alphabet_train/asl_alphabet_train/
    # or  raw_images/asl_alphabet_train/  depending on Kaggle packaging.
    candidates = list(RAW_DIR.rglob("asl_alphabet_train"))
    if candidates:
        # Pick the deepest one (most likely to be the leaf with letter folders)
        candidates.sort(key=lambda p: len(p.parts), reverse=True)
        return candidates[0]
    # Fallback: look for any folder that contains a subfolder named 'A'
    for p in RAW_DIR.rglob("A"):
        if p.is_dir():
            return p.parent
    print("ERROR: Could not locate training image folder inside the download.")
    print(f"Contents of {RAW_DIR}:")
    for item in sorted(RAW_DIR.rglob("*"))[:30]:
        print(" ", item)
    sys.exit(1)


def write_csv_header():
    """Create (or overwrite) the CSV with a header row."""
    DATA_DIR.mkdir(exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        header = [f"f{i}" for i in range(63)] + ["label"]
        writer.writerow(header)


def extract_landmarks_from_images(train_dir: Path):
    """
    Iterate over every letter folder, run MediaPipe on each image,
    and append valid rows to the CSV.
    """
    # Use static image mode — each image is independent
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,  # lower threshold for studio images
    ) as hands:

        total_written = 0
        total_skipped = 0

        for letter in sorted(LABELS):
            letter_dir = train_dir / letter
            if not letter_dir.is_dir():
                print(f"  WARNING: folder '{letter_dir}' not found — skipping.")
                continue

            # Collect all image paths for this letter
            images = sorted(
                p for p in letter_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if MAX_PER_LETTER:
                images = images[:MAX_PER_LETTER]

            written = skipped = 0

            with open(CSV_PATH, "a", newline="") as f:
                writer = csv.writer(f)

                for img_path in tqdm(images, desc=f"  [{letter}]", leave=False, ncols=72):
                    # Read image
                    bgr = cv2.imread(str(img_path))
                    if bgr is None:
                        skipped += 1
                        continue

                    # MediaPipe expects RGB
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb)

                    if not results.multi_hand_landmarks:
                        skipped += 1
                        continue

                    features = normalize_landmarks(results.multi_hand_landmarks[0])
                    if features is None:
                        skipped += 1
                        continue

                    writer.writerow(list(features) + [letter])
                    written += 1

            total_written += written
            total_skipped += skipped
            print(
                f"  [{letter}]  written: {written:4d}   "
                f"skipped (no hand detected): {skipped:4d}"
            )

        print(
            f"\nDone.  Total rows written: {total_written}   "
            f"Total skipped: {total_skipped}"
        )
        print(f"Dataset saved to: {CSV_PATH}")


def cleanup_raw_images():
    """Remove the downloaded raw images to free disk space."""
    import shutil
    print(f"\nDeleting raw images from {RAW_DIR} …")
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    print("Raw images deleted.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing CSV without prompting")
    args = parser.parse_args()

    print("=" * 65)
    print("ASL Landmark Dataset Builder")
    print("=" * 65)

    check_kaggle_credentials()

    # Skip download if raw images are already present
    if RAW_DIR.exists() and any(RAW_DIR.iterdir()):
        print(f"\nRaw images already present in {RAW_DIR} — skipping download.")
    else:
        download_dataset()

    train_dir = find_train_dir()
    print(f"\nTraining image folder: {train_dir}")

    # Check if CSV already has data — ask before overwriting (unless --overwrite)
    if CSV_PATH.exists():
        existing_lines = sum(1 for _ in open(CSV_PATH)) - 1  # minus header
        if existing_lines > 0 and not args.overwrite:
            ans = input(
                f"\n{CSV_PATH} already has {existing_lines} rows.\n"
                "Overwrite? [y/N]: "
            ).strip().lower()
            if ans != "y":
                print("Aborted — existing CSV kept.")
                sys.exit(0)

    print(f"\nExtracting landmarks (up to {MAX_PER_LETTER} images per letter) …")
    print("This will take 10–40 minutes depending on your CPU.\n")

    write_csv_header()
    extract_landmarks_from_images(train_dir)

    if DELETE_RAW:
        cleanup_raw_images()

    print("\nNext step → run:  venv\\Scripts\\python.exe src\\train.py")


if __name__ == "__main__":
    main()
