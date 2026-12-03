
# AgriPak Farms – Low Yield Prediction

## 1. Project Overview

This project aims to identify agricultural fields
that are at risk of low crop yield before harvest.

The project uses Machine Learning classification
to predict low-yield risk.

## 2. Dataset Information

Dataset: crop_data.csv

Total records: 50,000

Total columns: 10

Target column: low_yield_risk

Target values:
- 0 = Normal yield risk
- 1 = Low yield risk

## 3. Project Structure

```text
internship/
│
├── data/
├── src/
│   ├── prepare_data.py
│   ├── train_model.py
│   └── leakage_check.py
│
├── notebooks/
├── reports/
├── models/
│
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

## 4. Data Cleaning Decisions

The dataset was inspected before cleaning.

Findings:
- 50,000 records were present.
- No missing values were found.
- No duplicate rows were found.
- Numerical columns were converted to numeric types.
- Extra spaces were removed from categorical values.
- The target column was validated as binary.

Missing-value handling:
- Rows with missing target labels are removed.
- Missing numerical feature values are imputed
  using the training median.
- Missing categorical feature values are imputed
  using the training mode.

Feature imputation is performed inside the
Machine Learning pipeline to prevent data leakage.

## 5. Train-Test Split

The dataset was divided using:

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Stratification: Enabled

Files:
- train.csv
- test.csv

## 6. Baseline Model

Algorithm: Logistic Regression

Preprocessing:
- Median imputation for numerical features
- Most frequent imputation for categorical features
- StandardScaler for numerical features
- OneHotEncoder for categorical features

## 7. Evaluation Results

Accuracy: [Add actual result]

Precision: [Add actual result]

Recall: [Add actual result]

F1-score: [Add actual result]

## 8. Leakage Analysis

Correlation threshold: Absolute correlation > 0.90

The leakage analysis is performed using the
training dataset.

Each flagged feature must be manually investigated
to determine whether it is a genuine predictor
or a leakage feature.

Findings: [Add actual findings from leakage_report.csv]

## 9. How to Run the Project

Install dependencies:

pip install -r requirements.txt

Prepare and split data:

python src/prepare_data.py

Train baseline model:

python src/train_model.py

Perform leakage check:

python src/leakage_check.py

## 10. Future Improvements

- Improve model performance.
- Perform feature engineering.
- Compare different classification algorithms.
- Evaluate generalization on new agricultural data.


## Week 2 – Model Comparison

### Objective
Compare five machine learning algorithms for
low-yield risk prediction using Stratified
5-Fold Cross-Validation.

### Models Evaluated
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Support Vector Machine (SVM)

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score

### Cross-Validation
Stratified 5-Fold Cross-Validation was applied
to the Week 1 training dataset.

The same Week 1 train-test split was retained.
The test set was not used during model selection.

### Results
See:
results/model_comparison.csv

### Selected Project Model
Selected Model: [Your model name]

### Justification
Recall was considered particularly important
because missing a field at risk of low yield
could result in financial losses for AgriPak Farms.

The selected model was evaluated using
cross-validation and independent test-set
performance.

### Conclusion
The model comparison helped identify a
suitable machine learning model for
low-yield risk prediction.
