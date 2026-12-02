
import pandas as pd
import json
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------
# 1. Define paths
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "processed"

MODEL_DIR = ROOT_DIR / "models"

REPORT_DIR = ROOT_DIR / "reports"

TARGET = "low_yield_risk"


# --------------------------------
# 2. Load training and testing data
# --------------------------------

def load_data():

    print("Loading training and testing data...")

    train = pd.read_csv(DATA_DIR / "train.csv")

    test = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    return X_train, X_test, y_train, y_test


# --------------------------------
# 3. Create preprocessing pipeline
# --------------------------------

def create_model(X_train):

    numerical_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    # Complete ML pipeline
    model = Pipeline([
        (
            "preprocessing",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    return model


# --------------------------------
# 4. Train model
# --------------------------------

def train_model(model, X_train, y_train):

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    print("Model training completed!")

    return model


# --------------------------------
# 5. Evaluate model
# --------------------------------

def evaluate_model(model, X_test, y_test):

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    results = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }

    print("\n========== BASELINE RESULTS ==========")

    for metric, value in results.items():

        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return results


# --------------------------------
# 6. Save model and results
# --------------------------------

def save_results(model, results):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_DIR / "logistic_regression.joblib"
    )

    with open(
        REPORT_DIR / "baseline_metrics.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nModel saved successfully!")

    print("Metrics saved successfully!")


# --------------------------------
# 7. Main function
# --------------------------------

def main():

    X_train, X_test, y_train, y_test = load_data()

    model = create_model(X_train)

    model = train_model(
        model,
        X_train,
        y_train
    )

    results = evaluate_model(
        model,
        X_test,
        y_test
    )

    save_results(
        model,
        results
    )


if __name__ == "__main__":
    main()
