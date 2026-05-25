import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


DATA_PATH = "../data/adult.csv"
OUTPUT_PATH = "../dist/adult_preprocessed.csv"


# ---------- helpers ----------

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def impute_missing_categorical(df: pd.DataFrame) -> pd.DataFrame:
    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        mask = df[col] == "?"
        if mask.any():
            df.loc[mask, col] = df.loc[~mask, col].mode()[0]
    return df


def merge_infrequent_countries(df: pd.DataFrame, threshold: int = 40) -> pd.DataFrame:
    counts = df["native-country"].value_counts()
    infrequent = counts[counts < threshold].index
    df.loc[df["native-country"].isin(infrequent), "native-country"] = "Others"
    print("Remaining native-country values:", df["native-country"].nunique())
    return df


def binarize_categorical(df: pd.DataFrame) -> pd.DataFrame:
    categorical_cols = df.select_dtypes(include=["object"]).columns
    binaries = []

    for col in categorical_cols:
        dummies = pd.get_dummies(df[col]).astype(int)
        if col == "income":
            dummies.columns = ["income <= 50K", "income > 50K"]
        else:
            dummies.columns = [f"{col} = {v}" for v in dummies.columns]
        binaries.append(dummies)

    df = df.drop(columns=categorical_cols)
    return pd.concat([df] + binaries, axis=1)


# ---------- 3.4 Continuous binarization ----------

def equal_frequency_bins(series, n):
    return np.quantile(series, np.linspace(0, 1, n + 1))


def equal_width_bins(series, n):
    return np.linspace(series.min(), series.max(), n + 1)


def binarize_intervals(df, col, splits):
    binaries = {}

    for i in range(len(splits) - 1):
        left = splits[i]
        right = splits[i + 1]

        if i == 0:
            name = f"{col} <= {right:.2f}"
            mask = df[col] <= right
        elif right != np.inf:
            name = f"{left:.2f} < {col} <= {right:.2f}"
            mask = (df[col] > left) & (df[col] <= right)
        else:
            name = f"{col} > {left:.2f}"
            mask = df[col] > left

        binaries[name] = mask.astype(int)

    return pd.DataFrame(binaries)


def strip_plot(ax, series, splits, title, log=False):
    y = np.zeros(len(series))
    jitter = np.random.uniform(-0.05, 0.05, len(series))

    ax.scatter(series, y + jitter, s=6, alpha=0.25)

    for s in splits[1:-1]:
        ax.axvline(s, linestyle="--", linewidth=1, label=f"{s:.2f}")

    ax.set_title(title)
    ax.set_yticks([])
    ax.set_xlabel(title)

    ax.set_xticks(splits)
    ax.set_xticklabels([f"{s:.2f}" for s in splits], rotation=45)

    if log:
        ax.set_xscale("log")

    ax.legend(title="Split points", fontsize=8)


# ---------- main ----------

def main():
    Path("dist").mkdir(exist_ok=True)
    df = load_data(DATA_PATH)

    # 3.1
    df = impute_missing_categorical(df)

    # 3.2
    df = merge_infrequent_countries(df)

    # 3.3
    df = binarize_categorical(df)

    # # 3.4
    fig, axes = plt.subplots(5, 1, figsize=(13, 14))

    # age (equal frequency, 12)
    age_splits = equal_frequency_bins(df["age"], 12)
    age_bin = binarize_intervals(df, "age", age_splits)
    strip_plot(axes[0], df["age"], age_splits, "age")

    # education-num (equal width, 8)
    edu_splits = equal_width_bins(df["education-num"], 8)
    edu_bin = binarize_intervals(df, "education-num", edu_splits)
    strip_plot(axes[1], df["education-num"], edu_splits, "education-num")

    # capital-gain (fixed splits)
    cg_splits = np.array([0, 2000, 5700, 11500, 21500, 64000, np.inf])
    cg_bin = binarize_intervals(df, "capital-gain", cg_splits)
    strip_plot(axes[2], df["capital-gain"],
               cg_splits, "capital-gain", log=True)

    # capital-loss (fixed splits)
    cl_splits = np.array([0, 900, 2000, 3100, np.inf])
    cl_bin = binarize_intervals(df, "capital-loss", cl_splits)
    strip_plot(axes[3], df["capital-loss"],
               cl_splits, "capital-loss", log=True)

    # hours-per-week (equal width, 5)
    hpw_splits = equal_width_bins(df["hours-per-week"], 5)
    hpw_bin = binarize_intervals(df, "hours-per-week", hpw_splits)
    strip_plot(axes[4], df["hours-per-week"], hpw_splits, "hours-per-week")

    plt.tight_layout()
    plt.savefig('strip plots.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    # Remove continuous + fnlwgt
    df = df.drop(columns=[
        "age",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "fnlwgt"
    ])

    df = pd.concat([df, age_bin, edu_bin, cg_bin, cl_bin, hpw_bin], axis=1)

    print("Final feature count:", df.shape[1])
    df.to_csv(OUTPUT_PATH, index=False)
    print("Saved final dataset:", OUTPUT_PATH)

    assert not any(df.dtypes == bool), "Boolean columns still exist!"


if __name__ == "__main__":
    main()
