"""Train and evaluate a Decision Tree model for 3-class EEG stress classification."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "eeg_dataset.csv"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

TARGET = "stress"
NUMERIC_FEATURES = ["age", "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
CATEGORICAL_FEATURES = ["gender", "time_of_day"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def main():
    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Remove rows missing model inputs or target. No rows are removed
    # for the supplied dataset because it contains no missing values.
    data = df[required].dropna().copy()
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    labels = sorted(y.unique())
    report = classification_report(
        y_test, predictions, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    (RESULT_DIR / "classification_report.txt").write_text(
        "EEG Stress Classification - Decision Tree\n"
        f"Rows used: {len(data)}\n"
        f"Training rows: {len(X_train)}\n"
        f"Testing rows: {len(X_test)}\n"
        f"Accuracy: {accuracy:.4f}\n\n"
        f"Target class distribution:\n{y.value_counts().sort_index().to_string()}\n\n"
        f"Classification report:\n{report}\n"
        f"Confusion matrix (rows=true, columns=predicted):\n{matrix}\n",
        encoding="utf-8"
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=labels
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Decision Tree - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    classifier = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocessing"].get_feature_names_out()
    plt.figure(figsize=(22, 12))
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=[str(label) for label in classifier.classes_],
        filled=True,
        rounded=True,
        fontsize=8
    )
    plt.title("Decision Tree for EEG Stress Classification")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "decision_tree.png", dpi=200)
    plt.close()

    joblib.dump(model, RESULT_DIR / "decision_tree_model.joblib")

    summary = {
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy),
        "target": TARGET,
        "features": FEATURES,
        "max_depth": 5,
        "random_state": 42,
        "class_distribution": {
            str(k): int(v) for k, v in y.value_counts().sort_index().items()
        }
    }
    (RESULT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("Training and evaluation completed.")
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    print("Saved results in:", RESULT_DIR)

if __name__ == "__main__":
    main()
