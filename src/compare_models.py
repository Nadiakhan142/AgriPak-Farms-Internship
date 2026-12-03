
# ==========================================
# AGRIPAK FARMS - WEEK 2
# MODEL COMPARISON USING CROSS VALIDATION
# ==========================================

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.base import clone

import os

# ==========================================
# STEP 1: LOAD WEEK 1 TRAIN AND TEST DATA
# ==========================================

train_data = pd.read_csv("data/processed/train.csv")
test_data = pd.read_csv("data/processed/test.csv")

TARGET = "low_yield_risk"

X_train = train_data.drop(columns=[TARGET])
y_train = train_data[TARGET]

X_test = test_data.drop(columns=[TARGET])
y_test = test_data[TARGET]

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ==========================================
# STEP 2: PREPROCESSING
# ==========================================

# Identify numeric and categorical columns
numeric_columns = make_column_selector(dtype_include="number")
categorical_columns = make_column_selector(dtype_exclude="number")

# Process numerical features
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Process categorical features
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# ==========================================
# STEP 3: DEFINE FIVE ML MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "Support Vector Machine": SVC()
}

# ==========================================
# STEP 4: STRATIFIED 5-FOLD CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

results = []

# ==========================================
# STEP 5: TRAIN AND EVALUATE EACH MODEL
# ==========================================

for model_name, model in models.items():

    print("\nEvaluating:", model_name)

    # Create a pipeline
    pipeline = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("model", model)
    ])

    # Cross-validation on training data only
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    # Calculate mean and standard deviation
    accuracy_mean = cv_scores["test_accuracy"].mean()
    accuracy_std = cv_scores["test_accuracy"].std()

    precision_mean = cv_scores["test_precision"].mean()
    precision_std = cv_scores["test_precision"].std()

    recall_mean = cv_scores["test_recall"].mean()
    recall_std = cv_scores["test_recall"].std()

    f1_mean = cv_scores["test_f1"].mean()
    f1_std = cv_scores["test_f1"].std()

    # Train on the complete training set
    pipeline.fit(X_train, y_train)

    # Predict on the untouched test set
    y_pred = pipeline.predict(X_test)

    # Calculate test metrics
    test_accuracy = accuracy_score(y_test, y_pred)

    test_precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    test_recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    test_f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    # Save all results
    results.append({
        "Model": model_name,

        "CV Accuracy Mean": accuracy_mean,
        "CV Accuracy Std": accuracy_std,

        "CV Precision Mean": precision_mean,
        "CV Precision Std": precision_std,

        "CV Recall Mean": recall_mean,
        "CV Recall Std": recall_std,

        "CV F1 Mean": f1_mean,
        "CV F1 Std": f1_std,

        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1": test_f1
    })

# ==========================================
# STEP 6: CREATE COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4).to_string(index=False))

# ==========================================
# STEP 7: SAVE RESULTS
# ==========================================

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nResults saved successfully!")

# ==========================================
# END OF WEEK 2 MODEL COMPARISON
# ==========================================
