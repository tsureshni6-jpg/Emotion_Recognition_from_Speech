# CodeAlpha – Emotion Recognition from Speech

A machine-learning project that estimates emotion labels from speech audio. It extracts MFCC (Mel-Frequency Cepstral Coefficient) features using Librosa, trains classifiers with Scikit-learn, and provides a Flask web interface.

## 1. Project structure

```text
CodeAlpha_Emotion_Recognition_from_Speech/
├── app.py
├── generate_features.py
├── train.py
├── requirements.txt
├── data/
│   ├── raw/                 # Place extracted RAVDESS Actor folders here
│   └── processed/           # Feature CSV is generated here
├── models/                  # Trained model and metrics are generated here
├── static/
│   └── style.css
├── templates/
│   └── index.html
└── uploads/                 # Temporary uploads; files are deleted after prediction
```

## 2. Create and activate virtual environment (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Use Python 3.10 or 3.11 for the smoothest compatibility with audio packages.

## 3. Download the dataset

Use the **RAVDESS Audio-only** dataset from the official Ryerson Audio-Visual Database of Emotional Speech and Song project page:
https://zenodo.org/records/1188976

Download the audio-only archive, extract it, and copy the `Actor_01`, `Actor_02`, etc. folders into:

```text
data/raw/
```

Example:
```text
data/raw/Actor_01/03-01-05-01-02-01-01.wav
data/raw/Actor_02/...
```

Do not rename the WAV files. The script reads the emotion code from the original RAVDESS filename.

## 4. Extract audio features

```powershell
python generate_features.py
```

This creates `data/processed/features.csv`. It uses 40 MFCC coefficients and stores their mean and standard deviation (80 features per audio sample).

RAVDESS emotion codes used:
- 01 neutral
- 02 calm
- 03 happy
- 04 sad
- 05 angry
- 06 fearful
- 07 disgust
- 08 surprised

## 5. Train and evaluate models

```powershell
python train.py
```

The script compares Logistic Regression, Random Forest, and Extra Trees using a stratified train/test split. It prints accuracy and saves the best model to `models/emotion_model.joblib`, plus labels and evaluation metrics.

Your results will depend on the dataset files and split. Do not copy or claim a particular accuracy before running training.

## 6. Run the web app

```powershell
python app.py
```

Open this in your browser:

```text
http://127.0.0.1:5000
```

Upload a `.wav` audio file to see the predicted emotion.

## Important limitations

- This is an educational ML demonstration, not a psychological or clinical assessment.
- Emotion labels are estimates learned from acted speech in RAVDESS; real human emotions are more complex.
- Results can be affected by microphone quality, background noise, language, accent, speaker, and recording conditions.
- The model is trained on acted RAVDESS speech, so performance on natural everyday speech may be lower.
- Only WAV uploads are accepted by this starter app.

## GitHub repository

Suggested repository name:

`CodeAlpha_Emotion_Recognition_from_Speech`

Do not upload your virtual environment (`venv/`) or large raw dataset to GitHub. Include the code, README, and (if repository size permits) trained model/metrics. Follow CodeAlpha's submission instructions.
