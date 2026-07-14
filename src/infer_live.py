"""
infer_live.py — Real-time webcam inference with text builder.

Usage
-----
From the project root (after training):

    venv\\Scripts\\python.exe src\\infer_live.py

Features
--------
* Live webcam feed with hand landmarks drawn.
* Predicted ASL letter + confidence score overlaid in real time.
* Smoothing: the displayed prediction only updates after the same letter
  appears in SMOOTH_FRAMES consecutive frames (reduces flicker).
* Text builder: hold a sign steady for CONFIRM_SECONDS to "type" the
  letter into a running string.
* Key bindings while running:
    SPACE — insert a space into the built string.
    BACKSPACE — delete the last character.
    C — clear the entire built string.
    ESC — quit.

Configurable constants
----------------------
SMOOTH_FRAMES   — Number of consecutive identical predictions required
                  before the display updates.  Increase to reduce flicker;
                  decrease for faster response.  Default: 7.
CONFIRM_SECONDS — How long (seconds) you must hold a sign before it is
                  "typed" into the text string.  Default: 1.5.
MIN_CONFIDENCE  — Predictions below this threshold are ignored.  Default: 0.6.
"""

import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

# Allow importing sibling modules
sys.path.insert(0, str(Path(__file__).parent))

from model import SignClassifier
from preprocessing import FEATURE_DIM, NUM_CLASSES, index_to_label, normalize_landmarks

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "classifier.pt"

# ── Configurable inference parameters ─────────────────────────────────────────
SMOOTH_FRAMES   = 7      # consecutive identical preds before display update
CONFIRM_SECONDS = 1.5    # seconds to hold a sign to "type" it
MIN_CONFIDENCE  = 0.60   # ignore predictions below this confidence

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_model(device: torch.device) -> SignClassifier:
    """Load the trained checkpoint from disk."""
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}.")
        print("Please run train.py first.")
        sys.exit(1)

    model = SignClassifier()
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.to(device)
    print(
        f"Loaded model from {MODEL_PATH}  "
        f"(trained to val acc = {ckpt.get('val_acc', '?'):.2%})"
    )
    return model


def predict(
    model: SignClassifier,
    features: np.ndarray,
    device: torch.device,
) -> tuple[str, float]:
    """Run a single inference pass.

    Returns
    -------
    (letter, confidence) where confidence is in [0, 1].
    """
    x = torch.from_numpy(features).unsqueeze(0).to(device)  # (1, 63)
    with torch.no_grad():
        logits = model(x)                          # (1, 24)
        probs  = torch.softmax(logits, dim=1)      # (1, 24)
        conf, idx = probs[0].max(dim=0)
    return index_to_label(idx.item()), conf.item()


def put_text_with_bg(
    img,
    text: str,
    pos: tuple[int, int],
    font_scale: float = 0.8,
    thickness: int = 2,
    fg: tuple = (255, 255, 255),
    bg: tuple = (0, 0, 0),
):
    """Draw text with a dark background rect for readability."""
    x, y = pos
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    cv2.rectangle(img, (x - 5, y - th - 5), (x + tw + 5, y + baseline + 5), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg, thickness)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(device)

    # --- Smoothing state ---
    # A deque of the last SMOOTH_FRAMES raw predictions.
    # The displayed letter only changes when all entries agree.
    pred_buffer: deque[str] = deque(maxlen=SMOOTH_FRAMES)
    displayed_letter: str = ""

    # --- Text builder state ---
    built_text: str = ""
    # When did we start seeing the current letter continuously?
    hold_start: float | None = None
    # Which letter are we currently holding?
    holding_letter: str = ""
    # Prevent the same letter being typed twice without releasing
    last_typed: str = ""

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        sys.exit(1)

    print("\nLive inference started.")
    print("Keys: SPACE = space  |  BACKSPACE = delete  |  C = clear  |  ESC = quit")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            raw_letter  = ""
            raw_conf    = 0.0
            features    = None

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

            # Run model if hand detected
            if features is not None:
                raw_letter, raw_conf = predict(model, features, device)
                if raw_conf >= MIN_CONFIDENCE:
                    pred_buffer.append(raw_letter)
                else:
                    pred_buffer.clear()  # low-confidence, reset buffer
            else:
                pred_buffer.clear()     # no hand, reset buffer

            # Update displayed letter when buffer is full and unanimous
            if (
                len(pred_buffer) == SMOOTH_FRAMES
                and len(set(pred_buffer)) == 1
            ):
                displayed_letter = pred_buffer[0]
            elif not results.multi_hand_landmarks:
                displayed_letter = ""

            # ── Text-builder logic ───────────────────────────────────────────
            now = time.time()
            if displayed_letter and displayed_letter != last_typed:
                if displayed_letter == holding_letter:
                    # Still holding same letter — check if enough time elapsed
                    if hold_start and (now - hold_start) >= CONFIRM_SECONDS:
                        built_text += displayed_letter
                        last_typed = displayed_letter
                        hold_start = None  # reset hold timer
                else:
                    # New letter — start holding timer
                    holding_letter = displayed_letter
                    hold_start = now
            else:
                # Either no letter or we already typed this letter
                if displayed_letter != holding_letter:
                    holding_letter = ""
                    hold_start = None
                if not displayed_letter:
                    last_typed = ""  # allow typing same letter again after pause

            # ── Progress bar for hold timer ──────────────────────────────────
            hold_progress = 0.0
            if hold_start and displayed_letter == holding_letter and displayed_letter != last_typed:
                hold_progress = min((now - hold_start) / CONFIRM_SECONDS, 1.0)

            # ── Draw progress bar ────────────────────────────────────────────
            bar_x, bar_y, bar_w, bar_h = 10, h - 50, 300, 20
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
            filled = int(bar_w * hold_progress)
            if filled > 0:
                bar_color = (0, 255, 0) if hold_progress < 1.0 else (0, 200, 255)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), bar_color, -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

            # ── HUD ──────────────────────────────────────────────────────────
            # Big prediction display
            if displayed_letter:
                label_text = f"{displayed_letter}  ({raw_conf:.0%})"
                put_text_with_bg(
                    frame, label_text, (10, 60),
                    font_scale=2.0, thickness=3,
                    fg=(0, 255, 100),
                )
            else:
                put_text_with_bg(frame, "No hand / low confidence", (10, 60),
                                  font_scale=0.8, fg=(100, 100, 255))

            # Built text
            display_text = built_text if built_text else "(nothing typed yet)"
            put_text_with_bg(
                frame,
                f"Text: {display_text}",
                (10, h - 80),
                font_scale=0.75,
            )

            # Hold instruction
            if hold_progress > 0:
                put_text_with_bg(
                    frame,
                    f"Hold [{displayed_letter}] to type it …",
                    (320, h - 50 + 15),
                    font_scale=0.6,
                    fg=(0, 255, 200),
                )

            cv2.imshow("Sign Language - Live Inference", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:          # ESC
                break
            elif key == ord(" "): # SPACE — insert space
                built_text += " "
                last_typed = ""
            elif key == 8:        # BACKSPACE — delete last char
                built_text = built_text[:-1]
            elif key in (ord("c"), ord("C")):  # clear
                built_text = ""
                last_typed = ""

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal text: {built_text!r}")


if __name__ == "__main__":
    main()
