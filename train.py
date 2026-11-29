"""Train a scikit-learn Pipeline on the Iris dataset and save it with joblib
Run once:  python train.py
2021ICT14
"""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

iris = load_iris(as_frame=True)
# Column names with units, e.g. "sepal length (cm)". We keep the DataFrame so the
# pipeline remembers feature names and the API can send a DataFrame later.
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Preprocessing + model in ONE object -> the API never has to repeat scaling logic.
pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200)),
    ]
)
pipeline.fit(X_train, y_train)

accuracy = accuracy_score(y_test, pipeline.predict(X_test))
print(f"Test accuracy: {accuracy:.3f}")

joblib.dump(pipeline, MODEL_DIR / "iris_pipeline.joblib")

# Metadata the API exposes at /model-info
meta = {
    "model_type": "Pipeline(StandardScaler -> LogisticRegression)",
    "feature_names": list(X.columns),
    "classes": list(iris.target_names),
    "test_accuracy": round(float(accuracy), 4),
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
print("Saved model/iris_pipeline.joblib and model/metadata.json")
