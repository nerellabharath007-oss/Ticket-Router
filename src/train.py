
import os
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "params.yaml", "r") as f:
    params = yaml.safe_load(f)

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )
    }

    print(f"\n{'=' * 45}")
    print(f"{model_name} Evaluation")
    print(f"{'=' * 45}")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    return metrics


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["text"].fillna("")
    y_train = train_df["queue"]

    X_test = test_df["text"].fillna("")
    y_test = test_df["queue"]

    config = params["train"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    models = {
        "LogisticRegression": LogisticRegression(
            C=config["logistic_regression"]["C"],
            max_iter=config["logistic_regression"]["max_iter"],
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=config["random_forest"]["n_estimators"],
            max_depth=config["random_forest"]["max_depth"],
            min_samples_split=config["random_forest"]["min_samples_split"],
            random_state=config["random_forest"]["random_state"],
            n_jobs=config["random_forest"]["n_jobs"]
        )
    }

    results = {}

    for model_name, classifier in models.items():
        print(f"\nTraining {model_name}...")

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=config["max_features"],
                ngram_range=(
                    config["ngram_min"],
                    config["ngram_max"]
                ),
                sublinear_tf=True
            )),
            ("classifier", classifier)
        ])

        with mlflow.start_run(run_name=f"tfidf-{model_name}"):

            # Common hyperparameters
            mlflow.log_params({
                "algorithm": model_name,
                "vectorizer": "TF-IDF",
                "max_features": config["max_features"],
                "ngram_min": config["ngram_min"],
                "ngram_max": config["ngram_max"],
                "training_records": len(train_df),
                "testing_records": len(test_df)
            })

            # Model-specific hyperparameters
            if model_name == "LogisticRegression":
                mlflow.log_params({
                    "C": config["logistic_regression"]["C"],
                    "max_iter": config["logistic_regression"]["max_iter"]
                })

            elif model_name == "RandomForest":
                mlflow.log_params({
                    "n_estimators": config["random_forest"]["n_estimators"],
                    "max_depth": str(config["random_forest"]["max_depth"]),
                    "min_samples_split": config["random_forest"]["min_samples_split"],
                    "random_state": config["random_forest"]["random_state"],
                    "n_jobs": config["random_forest"]["n_jobs"]
                })

            pipeline.fit(X_train, y_train)

            metrics = evaluate_model(
                pipeline, X_test, y_test, model_name
            )

            mlflow.log_metrics(metrics)

            model_path = MODEL_DIR / f"{model_name.lower()}_model.pkl"
            joblib.dump(pipeline, model_path)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model"
            )

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name=f"ticket-router-{model_name.lower()}",
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree"
                ] if model_name == "RandomForest" else []
            )

            results[model_name] = metrics

            print(f"\nSaved model: {model_path}")

    print("\n\nMODEL PERFORMANCE COMPARISON")
    print("-" * 65)

    comparison = pd.DataFrame(results).T
    print(comparison.to_string())

    print("\nTraining of both models completed!")


if __name__ == "__main__":
    main()
