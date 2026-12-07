"""Train and evaluate an emotion classifier using extracted MFCC features."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = Path("data/processed/features.csv")
MODEL_DIR = Path("models")

def main():
    if not FEATURES.exists():
        raise SystemExit("Features file missing. Run: python generate_features.py")

    df = pd.read_csv(FEATURES)
    if "emotion" not in df or df["emotion"].nunique() < 2:
        raise SystemExit("The feature CSV must contain at least two emotion classes.")

    X = df.drop(columns=["emotion", "actor"], errors="ignore")
    y = df["emotion"]

    # Keep actors distributed across train/test using stratification by emotion.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
        ),
    }

    results = {}
    best_name, best_model, best_accuracy = None, None, -1
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = {
            "accuracy": round(float(accuracy), 4),
            "classification_report": classification_report(
                y_test, predictions, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=sorted(y.unique())
            ).tolist(),
        }
        print(f"{name}: accuracy = {accuracy:.4f}")
        if accuracy > best_accuracy:
            best_name, best_model, best_accuracy = name, model, accuracy

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "emotion_model.joblib")
    labels = sorted(y.unique())
    (MODEL_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "best_model": best_name,
        "accuracy": round(float(best_accuracy), 4),
        "models": results,
        "labels": labels,
    }, indent=2), encoding="utf-8")

    print(f"\nTraining complete. Best model: {best_name}")
    print(f"Test accuracy: {best_accuracy:.2%}")
    print("Saved model files in models/")

if __name__ == "__main__":
    main()
