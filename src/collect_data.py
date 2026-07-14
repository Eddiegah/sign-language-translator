"""
collect_data.py — Data collection mode.

Usage
-----
Activate your venv, then from the project root run:

    venv\\Scripts\\python.exe src\\collect_data.py

How it works
------------
1. The webcam opens showing a live feed with your hand landmarks drawn.
2. Press a letter key (a–z) to "arm" the collector for that letter.
   J and Z are excluded because they require motion.
3. While armed, press SPACE to capture a sample.  A sample = the
   current frame's normalized landmarks + the armed letter label.
   The sample is appended to data/landmarks.csv.
4. Press ESC to quit.

The on-screen overlay shows:
  - The currently armed letter (top-left).
  - The number of samples collected this session.
  - A per-letter sample count so you can balance the dataset.

Aim for at least 50–100 samples per letter for reasonable accuracy.
More is better.
"""

import csv
import os
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Allow importing from src/ when running as a script
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import LABELS, label_to_index, normalize_landmarks

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
CSV_PATH = DATA_DIR / "landmarks.csv"

# ── MediaPipe Hands setup ──────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ── Helpers ────────────────────────────────────────────────────────────────────

def ensure_csv_header():
    """Create the CSV file with a header row if it does not exist."""
    DATA_DIR.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            # 63 feature columns + 1 label column
            header = [f"f{i}" for i in range(63)] + ["label"]
            writer.writerow(header)
        print(f"Created {CSV_PATH}")


def count_samples_per_label() -> dict[str, int]:
    """Read the CSV and return a dict mapping letter → count."""
    counts = {lbl: 0 for lbl in LABELS}
    if CSV_PATH.exists():
        with open(CSV_PATH, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lbl = row.get("label", "")
                if lbl in counts:
                    counts[lbl] += 1
    return counts


def append_sample(features: np.ndarray, label: str):
    """Append one row to the CSV."""
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(features) + [label])


def put_text_with_bg(
    img,
    text: str,
    pos: tuple[int, int],
    font_scale: float = 0.7,
    thickness: int = 2,
    fg: tuple = (255, 255, 255),
    bg: tuple = (0, 0, 0),
):
    """Draw text with a dark background rectangle for readability."""
    x, y = pos
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    # Background rectangle
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 4), bg, -1)
    # Text
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg, thickness
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ensure_csv_header()
    counts = count_samples_per_label()
    session_count = 0
    armed_letter: str | None = None  # which letter we are collecting for

    # Feedback flash — briefly show a green flash when a sample is captured
    flash_until: float = 0.0

    # Try to open the default webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check that a camera is connected.")
        sys.exit(1)

    print("=" * 60)
    print("Data Collection Mode")
    print("Press a letter key (A-Z, excl. J and Z) to arm the collector.")
    print("Press SPACE to capture a sample for the armed letter.")
    print("Press ESC to quit.")
    print("=" * 60)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,         # single-hand detection only
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("WARNING: Failed to read frame from webcam.")
                break

            # Flip horizontally for a mirror-view experience
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # MediaPipe expects RGB; OpenCV gives BGR
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            features = None  # will be filled if a hand is detected

            # Draw landmarks if a hand is found
            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                features = normalize_landmarks(hand_lms)

            # Capture flash overlay
            if time.time() < flash_until:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            # ── HUD ──────────────────────────────────────────────────────────
            y_cursor = 30
            status = (
                f"Armed: [{armed_letter}]  |  Hand: {'YES' if features is not None else 'NO'}"
                if armed_letter
                else "Armed: [none]   Press a letter key to arm"
            )
            put_text_with_bg(frame, status, (10, y_cursor))
            y_cursor += 30

            put_text_with_bg(
                frame,
                f"Session samples: {session_count}   |   Press SPACE to capture",
                (10, y_cursor),
            )
            y_cursor += 30

            # Show per-letter count in a compact grid (6 columns)
            sorted_labels = sorted(counts.keys())
            cols = 6
            for i, lbl in enumerate(sorted_labels):
                col = i % cols
                row = i // cols
                color = (0, 200, 0) if lbl == armed_letter else (200, 200, 200)
                put_text_with_bg(
                    frame,
                    f"{lbl}:{counts[lbl]}",
                    (10 + col * 90, y_cursor + row * 25),
                    font_scale=0.55,
                    thickness=1,
                    fg=color,
                )

            cv2.imshow("Sign Language - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC — quit
                break

            elif key == ord(" "):  # SPACE — capture sample
                if armed_letter is None:
                    print("Press a letter key first to arm the collector.")
                elif features is None:
                    print("No hand detected — show your hand and try again.")
                else:
                    append_sample(features, armed_letter)
                    counts[armed_letter] += 1
                    session_count += 1
                    flash_until = time.time() + 0.15  # 150 ms green flash
                    print(
                        f"Captured sample for [{armed_letter}]  "
                        f"(total for this letter: {counts[armed_letter]})"
                    )

            elif 65 <= key <= 90 or 97 <= key <= 122:  # a letter was pressed
                letter = chr(key).upper()
                if letter in ("J", "Z"):
                    print("J and Z require motion — skipping.")
                elif letter not in LABELS:
                    print(f"'{letter}' is not in the label set.")
                else:
                    armed_letter = letter
                    print(f"Armed for letter [{armed_letter}]  — press SPACE to capture.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Total samples captured this session: {session_count}")
    print(f"Dataset location: {CSV_PATH}")


if __name__ == "__main__":
    main()
