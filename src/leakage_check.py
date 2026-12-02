
import pandas as pd

from pathlib import Path


# --------------------------------
# 1. Define paths
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "train.csv"

REPORT_DIR = ROOT_DIR / "reports"

TARGET = "low_yield_risk"

THRESHOLD = 0.90


# --------------------------------
# 2. Load training data
# --------------------------------

def load_data():

    print("Loading training data for leakage check...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Run prepare_data.py first."
        )

    df = pd.read_csv(DATA_PATH)

    return df


# --------------------------------
# 3. Calculate feature correlations
# --------------------------------

def calculate_correlations(df):

    print("\nCalculating feature correlations...")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    results = []

    for column in X.columns:

        feature = X[column]

        # Numerical feature
        if pd.api.types.is_numeric_dtype(feature):

            correlation = feature.corr(y)

            method = "Pearson correlation"

        # Categorical feature
        else:

            encoded = pd.get_dummies(
                feature,
                dtype=int
            )

            correlations = encoded.corrwith(y).dropna()

            if len(correlations) > 0:

                correlation = correlations.abs().max()

            else:

                correlation = float("nan")

            method = "Maximum absolute one-hot correlation"

        if pd.isna(correlation):
            correlation = None

        flagged = (
            correlation is not None
            and abs(correlation) > THRESHOLD
        )

        results.append({
            "feature": column,
            "correlation": correlation,
            "method": method,
            "flagged": flagged,
            "assessment": (
                "Needs manual investigation"
                if flagged
                else "No threshold flag"
            )
        })

    results_df = pd.DataFrame(results)

    return results_df


# --------------------------------
# 4. Display leakage findings
# --------------------------------

def display_results(results):

    print("\n========== FEATURE CORRELATIONS ==========")

    print(
        results.sort_values(
            by="correlation",
            key=lambda values: values.abs(),
            ascending=False,
            na_position="last"
        ).to_string(index=False)
    )

    flagged = results[results["flagged"]]

    print("\n========== POTENTIAL LEAKAGE ==========")

    if len(flagged) > 0:

        print(flagged.to_string(index=False))

        print(
            "\nInvestigate these features manually."
        )

    else:

        print(
            "No feature exceeded the 0.90 threshold."
        )

    return flagged


# --------------------------------
# 5. Save leakage report
# --------------------------------

def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = REPORT_DIR / "leakage_report.csv"

    results.to_csv(
        report_path,
        index=False
    )

    print("\nLeakage report saved:", report_path)


# --------------------------------
# 6. Main function
# --------------------------------

def main():

    df = load_data()

    results = calculate_correlations(df)

    display_results(results)

    save_report(results)


if __name__ == "__main__":
    main()
