"""
Extract MFCC-based features from the RAVDESS audio dataset.

Expected folder structure:
data/
  raw/
    Actor_01/
      03-01-05-01-02-01-01.wav
    Actor_02/
      ...

Download the RAVDESS Audio-only dataset and extract its Actor folders into data/raw.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

DATA_DIR = Path("data/raw")
OUTPUT = Path("data/processed/features.csv")

# RAVDESS emotion codes (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=3.5, offset=0.2)
    if y.size == 0:
        raise ValueError("Audio file is empty")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    # Mean and standard deviation for each MFCC coefficient
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

def main():
    if not DATA_DIR.exists():
        raise SystemExit(
            "Dataset folder not found. Download RAVDESS Audio-only, extract Actor folders into data/raw."
        )

    rows = []
    wav_files = list(DATA_DIR.rglob("*.wav"))
    if not wav_files:
        raise SystemExit("No .wav files found under data/raw. Check the extracted RAVDESS folder.")

    for index, path in enumerate(wav_files, 1):
        # RAVDESS filename: modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav
        parts = path.stem.split("-")
        if len(parts) != 7 or parts[2] not in EMOTIONS:
            continue
        try:
            feature = extract_features(path)
            rows.append([*feature, EMOTIONS[parts[2]], parts[-1]])
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
        if index % 100 == 0:
            print(f"Processed {index}/{len(wav_files)} files")

    if not rows:
        raise SystemExit("No valid RAVDESS files were processed.")

    columns = [f"mfcc_mean_{i}" for i in range(40)] + [f"mfcc_std_{i}" for i in range(40)] + ["emotion", "actor"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(rows)} audio samples to {OUTPUT}")

if __name__ == "__main__":
    main()
