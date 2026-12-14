# 🎤 Spoken Digit Recognition using CNNs

An end-to-end deep learning pipeline that recognizes spoken digits (0–9) from audio. Audio clips are converted into Mel spectrograms and classified by a Convolutional Neural Network. Experiments are tracked with **MLflow**, and the trained model is served through a **FastAPI** web app that supports `.wav` upload and live microphone recording.

> Course project for **Deep Learning (DL)**

---

## Features

- Mel spectrogram feature extraction with `librosa`
- Lightweight 3-block CNN with Batch Normalization, Global Average Pooling and Dropout
- Training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- MLflow experiment tracking (metrics, hyperparameters, model artifacts)
- FastAPI web interface: upload a `.wav` file or record from the microphone
- Waveform plot of the input audio alongside the predicted digit
- Predictions in about 1–2 seconds

## Results

| Metric | Value |
|---|---|
| Training accuracy | ~96% |
| Validation accuracy | ~98.5% |
| Training loss | ~0.20 |
| Validation loss | ~0.145 |

Training and validation curves stay close together and converge smoothly, with no sign of heavy overfitting.

## Dataset

- **Format:** `.wav` files, 8000 Hz sampling rate, short clips of human speech
- **Classes:** 10 (digits 0–9), roughly balanced
- **Size:** 3,000 samples (2,400 train / 600 test)
- **Labeling:** the label is the first character of the filename (e.g. `2_jackson_35.wav` → digit `2`)

Place raw audio in `data/raw/`. Preprocessed arrays are saved to `data/processed/` as `X.npy` and `y.npy`.

## Preprocessing Pipeline

1. Load audio with `librosa` at 8 kHz
2. Compute a Mel spectrogram (`n_mels=64`, `n_fft=512`, `hop_length=128`)
3. Convert power to dB (`ref=np.max`)
4. Min-max normalize to the range [0, 1]
5. Reshape to `(64, 64, 1)`
6. One-hot encode labels
7. Stratified 80/20 train/test split

## Model Architecture

| Layer | Specification |
|---|---|
| Input | (64, 64, 1) |
| Conv2D + BatchNorm + ReLU + MaxPool | 32 filters, 3×3, same padding |
| Conv2D + BatchNorm + ReLU + MaxPool | 64 filters, 3×3, same padding |
| Conv2D + BatchNorm + ReLU + MaxPool | 128 filters, 3×3, same padding |
| GlobalAveragePooling2D | – |
| Dense + ReLU | 64 units |
| Dropout | 0.3 |
| Output (Dense + Softmax) | 10 units |

**Training setup:** Adam optimizer, categorical cross-entropy loss, 60 epochs, batch size 16.

**Callbacks:**
- `EarlyStopping` on `val_loss` (patience 5, restores best weights)
- `ModelCheckpoint` saves the best model to `models/best_model.h5`
- `ReduceLROnPlateau` on `val_loss` (factor 0.3, patience 3)

## Project Structure

```
spoken_digit/
├── api/
│   └── main.py              # FastAPI app (prediction endpoint + web UI)
├── data/
│   ├── raw/                 # Original .wav files
│   └── processed/           # X.npy, y.npy
├── models/
│   └── best_model.h5        # Best saved model
├── src/
│   ├── config.py            # Paths and hyperparameters
│   ├── data_loader.py       # Loads data and creates the train/test split
│   ├── feature_extractor.py # Mel spectrogram extraction
│   ├── preprocess_data.py   # Builds X.npy / y.npy from raw audio
│   ├── model.py             # CNN definition
│   └── train.py             # Training script with MLflow logging
├── uploads/                 # Files uploaded through the web app
├── mlflow.db                # MLflow tracking store (auto-created)
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone and set up the environment

```bash
git clone <your-repo-url>
cd spoken_digit

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Main dependencies: `tensorflow`, `librosa`, `numpy`, `scikit-learn`, `mlflow`, `fastapi`, `uvicorn`, `python-multipart`, `plotly`.

### 2. Preprocess the data

Put your `.wav` files in `data/raw/`, then run:

```bash
python -m src.preprocess_data
```

### 3. Train the model

```bash
python -m src.train
```

The best model is saved to `models/best_model.h5`.

### 4. View experiments in MLflow

```bash
mlflow ui
```

Open http://127.0.0.1:5000 to see accuracy and loss curves, hyperparameters and logged models.

### 5. Run the web app

```bash
python -m uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000, then either record audio with the microphone or upload a `.wav` file and click **Predict**. The app shows the predicted digit, an audio player and a waveform plot.

## How It Works

```
Audio (.wav) → Mel Spectrogram (64×64×1) → CNN → Softmax → Predicted digit (0–9)
```

Early convolutional layers pick up simple time–frequency patterns, and deeper layers learn digit-specific speech features. Global Average Pooling keeps the model small and reduces overfitting.

## Tech Stack

- **Deep learning:** TensorFlow / Keras
- **Audio processing:** librosa
- **Experiment tracking:** MLflow
- **Backend:** FastAPI + Uvicorn
- **Frontend:** HTML, with Plotly for waveform visualization

## Future Work

- Extend to voice-command and multilingual recognition
- Add data augmentation (noise, time-shift, pitch-shift) for robustness to real-world audio
- Evaluate on a separate held-out test set and report per-class metrics (confusion matrix)
- Containerize with Docker for easier deployment

## License

This project was created for academic purposes. Add a license of your choice (e.g. MIT) if you plan to publish it.
