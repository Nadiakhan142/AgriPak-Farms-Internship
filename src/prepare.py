
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------
# 1. Define project paths
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "crop_data.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed"

TARGET = "low_yield_risk"

RANDOM_STATE = 42


# --------------------------------
# 2. Load dataset
# --------------------------------

def load_data():

    print("Loading AgriPak dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Original shape:", df.shape)

    return df


# --------------------------------
# 3. Clean dataset
# --------------------------------

def clean_data(df):

    print("\nCleaning dataset...")

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # Remove extra spaces from categorical values
    for col in df.select_dtypes(include="object").columns:

        df[col] = df[col].str.strip()

        df[col] = df[col].replace("", pd.NA)

    # Convert numerical columns to numeric types
    numeric_columns = [
        "rainfall_mm",
        "temperature_c",
        "fertilizer_used",
        "irrigation_used",
        "days_to_harvest",
        TARGET
    ]

    for col in numeric_columns:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # Check target column
    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found!"
        )

    # Remove records with missing target
    before_target_drop = len(df)

    df = df.dropna(subset=[TARGET])

    print(
        "Rows removed due to missing target:",
        before_target_drop - len(df)
    )

    # Target must contain only 0 and 1
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    df[TARGET] = df[TARGET].astype(int)

    # Remove duplicate records
    before_duplicates = len(df)

    df = df.drop_duplicates()

    print(
        "Duplicate rows removed:",
        before_duplicates - len(df)
    )

    # Check missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum())

    print("\nFinal cleaned shape:", df.shape)

    return df


# --------------------------------
# 4. Save cleaned dataset
# --------------------------------

def save_cleaned_data(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned_path = OUTPUT_DIR / "cleaned_data.csv"

    df.to_csv(
        cleaned_path,
        index=False
    )

    print("\nCleaned dataset saved:", cleaned_path)


# --------------------------------
# 5. Train-test split
# --------------------------------

def split_data(df):

    print("\nCreating train-test split...")

    X = df.drop(columns=[TARGET])

    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Save target together with features
    train_data = X_train.copy()
    train_data[TARGET] = y_train

    test_data = X_test.copy()
    test_data[TARGET] = y_test

    train_data.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    test_data.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    print("Training rows:", len(train_data))
    print("Testing rows:", len(test_data))

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))

    print("\nTrain-test split completed!")


# --------------------------------
# 6. Main function
# --------------------------------

def main():

    df = load_data()

    df = clean_data(df)

    save_cleaned_data(df)

    split_data(df)

    print("\nData preparation completed successfully!")


if __name__ == "__main__":
    main()
