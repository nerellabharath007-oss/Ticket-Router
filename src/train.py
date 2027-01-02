
import os
<<<<<<< HEAD
import yaml
=======
>>>>>>> 66a0430006d6832d3046b264a90b1eaa7bc326b1
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
<<<<<<< HEAD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

=======
from sklearn.ensemble import RandomForestClassifier
>>>>>>> 66a0430006d6832d3046b264a90b1eaa7bc326b1
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

<<<<<<< HEAD
with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

=======
>>>>>>> 66a0430006d6832d3046b264a90b1eaa7bc326b1
TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


<<<<<<< HEAD
def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )
    }

    print(f"\n{'=' * 45}")
    print(f"{model_name} Evaluation")
    print(f"{'=' * 45}")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    return metrics


=======
>>>>>>> 66a0430006d6832d3046b264a90b1eaa7bc326b1
def main():

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["text"]
    y_train = train_df["queue"]

    X_test = test_df["text"]
    y_test = test_df["queue"]

<<<<<<< HEAD
    config = params["train"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Define both models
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

            mlflow.log_param("algorithm", model_name)
            mlflow.log_param("vectorizer", "TF-IDF")
            mlflow.log_param("max_features", config["max_features"])
            mlflow.log_param("ngram_range", "1,2")
            mlflow.log_param("training_records", len(train_df))
            mlflow.log_param("testing_records", len(test_df))

            pipeline.fit(X_train, y_train)

            metrics = evaluate_model(
                pipeline,
                X_test,
                y_test,
                model_name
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
                ]
            )


            results[model_name] = metrics

            print(f"\nSaved model: {model_path}")

    # Compare model performance
    print("\n\nMODEL COMPARISON")
    print("-" * 65)

    comparison = pd.DataFrame(results).T
    print(comparison)

    print("\nTraining of both models completed!")
=======
    vectorizer_max_features = 5000
    n_estimators = 200
    max_depth = None

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=vectorizer_max_features,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    with mlflow.start_run(run_name="tfidf-random-forest"):

        mlflow.log_param("algorithm", "RandomForestClassifier")
        mlflow.log_param("vectorizer", "TF-IDF")
        mlflow.log_param("max_features", vectorizer_max_features)
        mlflow.log_param("ngram_range", "1,2")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", str(max_depth))
        mlflow.log_param("training_records", len(train_df))
        mlflow.log_param("testing_records", len(test_df))

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        print("\nModel evaluation:")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model_path = MODEL_DIR / "ticket_router_model.pkl"
        joblib.dump(model, model_path)

        mlflow.log_artifact(str(model_path), artifact_path="model")

        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("\nModel saved:", model_path)
        print("MLflow tracking URI:", TRACKING_URI)
>>>>>>> 66a0430006d6832d3046b264a90b1eaa7bc326b1


if __name__ == "__main__":
    main()
