"""
preprocess.py
--------------
Cleaning + feature engineering pipeline for smartphone_cleaned_v5.csv

Usage:
    from preprocess import load_and_clean
    df = load_and_clean("data/smartphone_cleaned_v5.csv")

Or run directly:
    python preprocess.py
"""

import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV."""
    df = pd.read_csv(path)
    # Force plain 'object' dtype for text columns instead of pandas' newer
    # native StringDtype. This keeps saved .pkl files loadable on older
    # pandas/sklearn installs (e.g. a typical Anaconda environment), which
    # otherwise fail with errors when unpickling StringDtype arrays.
    for col in df.select_dtypes(include=["object", "string", "str"]).columns:
        df[col] = df[col].astype(object)
    # pandas 3.x also defaults the *column index itself* to the new string
    # dtype (df.columns.dtype == 'str'), which is equally incompatible with
    # older pandas when unpickling. Force it back to plain object too.
    df.columns = df.columns.astype(object)
    return df


def clean_structural_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """
    Some NaNs aren't 'missing' - they mean the feature doesn't apply.
    e.g. fast_charging is NaN whenever fast_charging_available == 0.
    """
    df = df.copy()

    # No fast charging -> 0 watts, not unknown
    df.loc[df["fast_charging_available"] == 0, "fast_charging"] = 0
    df["fast_charging"] = df["fast_charging"].fillna(0)

    # No expandable memory -> 0, not unknown
    df.loc[df["extended_memory_available"] == 0, "extended_upto"] = 0
    df["extended_upto"] = df["extended_upto"].fillna(0)

    return df


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle genuinely missing values (not structural).
    Numeric -> median (by processor_brand where sensible), categorical -> mode/'unknown'.
    """
    df = df.copy()

    # Categorical columns: fill with 'unknown'
    for col in ["processor_brand", "os"]:
        df[col] = df[col].fillna("unknown")

    # Numeric columns with a handful of missing values: median imputation
    numeric_fill_median = [
        "rating",
        "num_cores",
        "processor_speed",
        "battery_capacity",
        "num_front_cameras",
        "primary_camera_front",
    ]
    for col in numeric_fill_median:
        df[col] = df[col].fillna(df[col].median())

    return df


def parse_resolution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split 'resolution' (e.g. '1440 x 3216 ') into numeric width/height
    and derive pixel density proxy (total pixels).
    """
    df = df.copy()
    res_split = df["resolution"].str.strip().str.split(r"\s*x\s*", expand=True)
    df["resolution_width"] = pd.to_numeric(res_split[0], errors="coerce")
    df["resolution_height"] = pd.to_numeric(res_split[1], errors="coerce")
    df["total_pixels"] = df["resolution_width"] * df["resolution_height"]
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer a few useful derived features for modeling."""
    df = df.copy()

    # Normalize brand/model text
    df["brand_name"] = df["brand_name"].str.strip().str.lower()
    df["model"] = df["model"].str.strip()

    # Value-for-money style ratios (guard against div-by-zero)
    df["ram_per_rupee"] = df["ram_capacity"] / df["price"].replace(0, np.nan)
    df["storage_per_rupee"] = df["internal_memory"] / df["price"].replace(0, np.nan)

    # Simple binary encodings already exist (has_5g, has_nfc, has_ir_blaster) -> ensure bool -> int
    for col in ["has_5g", "has_nfc", "has_ir_blaster"]:
        df[col] = df[col].astype(int)

    # Camera "power" proxy
    df["total_rear_camera_mp"] = df["primary_camera_rear"] * df["num_rear_cameras"]

    return df


def encode_categoricals(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """
    One-hot encode categorical columns for ML models.
    Keep the original columns too (drop them yourself downstream if needed).
    """
    if columns is None:
        columns = ["brand_name", "processor_brand", "os"]
    df = df.copy()
    df = pd.get_dummies(df, columns=columns, prefix=columns, dummy_na=False)
    return df


def remove_duplicates_and_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and obviously bad rows (e.g. price <= 0)."""
    df = df.copy()
    df = df.drop_duplicates()
    df = df[df["price"] > 0]
    return df


def load_and_clean(path: str, encode: bool = False) -> pd.DataFrame:
    """
    Full pipeline: load -> clean structural zeros -> clean missing ->
    parse resolution -> feature engineer -> (optionally) encode -> dedupe.

    Set encode=False if you want to keep raw categorical columns
    (e.g. for the recommendation system, which likely needs brand/model
    as readable text). Set encode=True for feeding a price regression model.
    """
    df = load_data(path)
    df = clean_structural_zeros(df)
    df = clean_missing_values(df)
    df = parse_resolution(df)
    df = add_features(df)
    df = remove_duplicates_and_outliers(df)

    if encode:
        df = encode_categoricals(df)

    return df


if __name__ == "__main__":
    df = load_and_clean("data/smartphone_cleaned_v5.csv", encode=False)
    print(f"Cleaned dataset shape: {df.shape}")
    print(df.isna().sum()[df.isna().sum() > 0])
    print(df.head())
