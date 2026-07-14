# Real-Time ASL Sign Language Translator

A Python desktop application that uses your webcam and MediaPipe to
detect hand shapes in real time, classify them as ASL alphabet letters
(A–X, excluding J and Z), and display both the predicted letter and a
running "typed" text string on screen.

---

## Scope limitations (important)

- **Static letters only** — J and Z require motion and are excluded.
- **Single-hand signs only** — two-hand signs are not supported.
- **No word/sentence recognition** — this is letter-by-letter.
- **Local desktop app only** — no web frontend, no deployment.
- You must **collect your own data and train the model yourself**.
  No pretrained model is included.

---

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.9–3.12 (3.11 recommended). MediaPipe does **not** support 3.13+. |
| Webcam | Any USB or built-in webcam. |
| Windows | Primary target platform. Linux/macOS should work but are not tested. |
| Disk space | ~2 GB for dependencies (mostly PyTorch and JAX). |

> **OneDrive warning** — If your project folder is inside OneDrive
> (e.g. `C:\Users\you\OneDrive\...`), move it outside OneDrive first.
> OneDrive's "Files On-Demand" feature keeps binary files as stubs on
> disk, which causes `DLL load failed` errors when Python tries to
> import compiled packages like MediaPipe and matplotlib.  Use a path
> like `C:\Projects\sign-language-translator` instead.

---

## Quick start

### 1 — Set up the environment

```powershell
# Verify Python 3.11 is available (adjust if needed)
py -0

# Create the virtual environment with Python 3.11
py -3.11 -m venv venv

# Activate
venv\Scripts\Activate.ps1   # PowerShell
# or
venv\Scripts\activate.bat   # CMD

# Install pinned dependencies
pip install -r requirements.txt

# Verify all imports work
python -c "import mediapipe; import matplotlib; import cv2; import torch; print('All imports OK')"
```

If you see `All imports OK`, you are ready to go.

### 2 — Get training data

**Option A — Use your own webcam** (`collect_data.py`)

```powershell
venv\Scripts\python.exe src\collect_data.py
```

- Press a **letter key** (A–Z, except J and Z) to "arm" the collector.
- Form that hand shape and press **SPACE** to capture a sample.
- Aim for **50–100 samples per letter** for reasonable accuracy.
- Press **ESC** to quit.  Samples land in `data/landmarks.csv`.

**Option B — Use the public Kaggle ASL Alphabet dataset** (`build_dataset.py`)

This downloads 87,000 studio images and runs MediaPipe over them
automatically to produce `data/landmarks.csv`.  No webcam needed.

1. Sign up at [kaggle.com](https://www.kaggle.com) (free).
2. Go to **Account → Settings → API → Create New Token** → downloads `kaggle.json`.
3. Move `kaggle.json` to `C:\Users\<YourName>\.kaggle\kaggle.json`
   (create the `.kaggle` folder if it doesn't exist).
4. Run:

```powershell
venv\Scripts\python.exe src\build_dataset.py
```

This takes **10–40 minutes** (downloads ~1 GB, then runs MediaPipe on ~7,200 images
— 300 per letter × 24 letters by default).  Raw images are deleted afterwards.

### 3 — Train the model

```powershell
venv\Scripts\python.exe src\train.py
```

- Trains for 100 epochs; prints train/val accuracy each epoch.
- Saves the best checkpoint to `models/classifier.pt`.
- Saves a confusion-matrix plot to `results/confusion_matrix.png`.
- Saves a training log to `results/training_log.txt`.

### 4 — Run live inference

```powershell
venv\Scripts\python.exe src\infer_live.py
```

- The predicted letter and confidence are overlaid on the webcam feed.
- Hold a sign steady for **1.5 seconds** to "type" it into the running text.
- **SPACE** — insert a space.
- **BACKSPACE** — delete the last character.
- **C** — clear the text entirely.
- **ESC** — quit.

---

## Project structure

```
sign-language-translator/
├── data/
│   └── landmarks.csv       # collected/extracted dataset (gitignored)
├── src/
│   ├── build_dataset.py    # download Kaggle images → extract landmarks
│   ├── collect_data.py     # webcam data collection mode
│   ├── preprocessing.py    # normalization, shared by all scripts
│   ├── model.py            # MLP model definition
│   ├── train.py            # training script
│   └── infer_live.py       # real-time webcam inference + text builder
├── models/
│   └── classifier.pt       # trained model (gitignored)
├── results/
│   ├── confusion_matrix.png
│   └── training_log.txt
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Pinned dependencies

```
mediapipe==0.10.21
opencv-python==4.10.0.84
torch==2.3.1
numpy==1.26.4
matplotlib==3.8.4
scikit-learn==1.5.1
```

---

## Troubleshooting

### `DLL load failed while importing _c_internal_utils` (matplotlib / mediapipe)

This is a missing Visual C++ Redistributable issue on Windows.

**Fix:**

1. Download and install **both** x64 and x86 redistributables:
   - x64: https://aka.ms/vs/17/release/vc_redist.x64.exe
   - x86: https://aka.ms/vs/17/release/vc_redist.x86.exe
2. **Restart your machine** (not just the terminal — the DLLs need to
   be registered system-wide).
3. Re-run the import verification command:
   ```powershell
   venv\Scripts\python.exe -c "import mediapipe; import matplotlib; import cv2; import torch; print('All imports OK')"
   ```

---

### MediaPipe install fails on Python 3.13+

MediaPipe does not yet publish wheels for Python 3.13.  You must use
Python 3.9–3.12.

```powershell
py -3.11 -m venv venv
```

Do not use a bare `python -m venv venv` if your system default is 3.13+.

---

### `mediapipe==0.10.21` not found on PyPI

PyPI occasionally removes old patch versions.  If this exact version is
unavailable, install the closest patch version in the 0.10.x series:

```powershell
pip install "mediapipe>=0.10.18,<0.11"
```

---

### OneDrive path causes DLL errors

Move the project folder outside OneDrive, e.g. to `C:\Projects\sign-language-translator`,
then delete and recreate the virtual environment at the new path.

---

### Webcam not opening

- Make sure no other application (Teams, Zoom, OBS) has the camera locked.
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` if you
  have multiple cameras.

---

### Low accuracy after training

- Collect more samples — 50+ per letter is a minimum.
- Keep lighting consistent between collection and inference.
- Try to vary hand positions slightly during collection so the model
  generalises to minor position differences.
- Check the confusion matrix (`results/confusion_matrix.png`) to see
  which letters are being confused; recollect data for those.

---

## How it works (brief)

1. **Webcam** → raw BGR frames via OpenCV.
2. **MediaPipe Hands** → 21 3-D landmarks per hand, one hand maximum.
3. **Normalization** (`preprocessing.py`) → translate to wrist origin,
   scale by max-distance → 63 floats invariant to position and scale.
4. **MLP classifier** (`model.py`) → 3-layer network (63 → 128 → 64 → 24)
   trained on the collected landmarks.
5. **Smoothing** → prediction buffer of N frames; display only updates
   when the last N frames all agree.
6. **Text builder** → timer-based: hold a sign steady for 1.5 s to "type" it.
