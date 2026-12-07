from pathlib import Path
import joblib
import librosa
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
ALLOWED_EXTENSIONS = {"wav"}

MODEL_PATH = Path("models/emotion_model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=3.5, offset=0.2)
    if y.size == 0:
        raise ValueError("The uploaded audio is empty.")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).reshape(1, -1)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    if request.method == "POST":
        if model is None:
            error = "Trained model not found. Please run python train.py first."
        elif "audio" not in request.files or request.files["audio"].filename == "":
            error = "Please choose a WAV audio file."
        else:
            audio = request.files["audio"]
            if not allowed_file(audio.filename):
                error = "Please upload a .wav file. Other formats are not supported."
            else:
                os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
                filename = secure_filename(audio.filename)
                path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                try:
                    audio.save(path)
                    features = extract_features(path)
                    label = model.predict(features)[0]
                    confidence = None
                    if hasattr(model, "predict_proba"):
                        confidence = round(float(np.max(model.predict_proba(features))) * 100, 2)
                    prediction = {"emotion": str(label), "confidence": confidence}
                except Exception as exc:
                    error = f"Could not process this audio: {exc}"
                finally:
                    if os.path.exists(path):
                        os.remove(path)
    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(debug=True)
