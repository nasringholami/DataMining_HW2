import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "../data./adult.csv"

COMMON_MISSING_TOKENS = ["?", "NA", "N/A", "Unknown", ""]


def load_data(path: str) -> pd.DataFrame:
    """Load the Adult dataset."""
    return pd.read_csv(path)


def list_numerical_attributes(df: pd.DataFrame) -> list:
    """List numerical attributes."""
    return df.select_dtypes(include=["int64", "float64"]).columns.tolist()


def count_unique_values(df: pd.DataFrame) -> pd.DataFrame:
    """Count unique values for each attribute."""
    return pd.DataFrame({
        "attribute": df.columns,
        "unique_values": [df[col].nunique(dropna=False) for col in df.columns]
    })


def list_workclass_values(df: pd.DataFrame) -> list:
    """List unique values for the workclass attribute."""
    return sorted(df["workclass"].unique())


def discover_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
   Discover missing values.
   - Numerical: NaN
   - Categorical: repeated placeholder
   """
    results = []

    # Numerical missing values
    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            results.append(col, "NaN", missing_count)

    # Categorical missing values (discovered)
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in categorical_cols:
        for token in COMMON_MISSING_TOKENS:
            count = (df[col] == token).sum()
            if count > 0:
                results.append((col, token, count))

    return pd.DataFrame(
        results,
        columns=["attribute", "suspected_missing_value", "record_count"]
    ).drop_duplicates()


def percentage_us_native(df: pd.DataFrame) -> float:
    """Percentage of individuals from the United States."""
    us_count = (df["native-country"] == "United-States").sum()
    return (us_count/len(df))*100


def plot_native_country(df: pd.DataFrame) -> None:
    """Bar plot for native-country excluding United States."""
    country_counts = (
        df[df["native-country"] != "United-States"]["native-country"]
        .value_counts()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 6))
    country_counts.plot(kind="bar")
    plt.title("Native Country Distribution (Excluding United States)")
    plt.xlabel("Country")
    plt.ylabel("Number of Individuals")
    plt.tight_layout()
    plt.savefig('Native Country Distribution.png',
                dpi=300, bbox_inches='tight')
    plt.show()


def main():
    df = load_data(DATA_PATH)
    rows = []

    print("\n1. Numerical Attributes:")
    print(list_numerical_attributes(df))

    print("\n2. Unique Values per Attribute:")
    print(count_unique_values(df).to_string(index=False))

    print("\n3. Unique values for 'workclass':")
    print(list_workclass_values(df))

    print("\n4. Discovered Missing Values:")
    print(discover_missing_values(df).to_string(index=False))

    print("\n5. Percentage of individuals from the United States:")
    print(f"{percentage_us_native(df):.2f}%")

    plot_native_country(df)


if __name__ == "__main__":
    main()
