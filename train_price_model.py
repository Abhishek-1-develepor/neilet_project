"""
train_price_model.py
---------------------
Trains a regression model to predict smartphone price from specs.

Usage:
    python train_price_model.py
Produces:
    models/price_model.pkl  (dict with 'model', 'feature_columns', 'log_target': True)
"""

import numpy as np
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error

from preprocess import load_and_clean

# Columns that must NEVER be used as features - they're derived from price
# itself (ram_per_rupee, storage_per_rupee) and would leak the target.
LEAKY_COLUMNS = ["ram_per_rupee", "storage_per_rupee"]

# Non-predictive identifier columns, plus the raw resolution string
# (already parsed into resolution_width/height/total_pixels by preprocess.py)
DROP_COLUMNS = ["model", "resolution"] + LEAKY_COLUMNS

TARGET = "price"


def build_dataset(csv_path: str):
    df = load_and_clean(csv_path, encode=False)

    y = df[TARGET].copy()
    X = df.drop(columns=[TARGET] + DROP_COLUMNS)

    # One-hot encode categoricals now, on the feature set only
    cat_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()
    X = pd.get_dummies(X, columns=cat_cols, prefix=cat_cols)

    return X, y


def train():
    X, y = build_dataset("data/smartphone_cleaned_v5.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Log-transform target since price is heavily right-skewed
    y_train_log = np.log1p(y_train)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train_log)

    # Evaluate on original price scale
    preds_log = model.predict(X_test)
    preds = np.expm1(preds_log)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)

    print(f"Test MAE:  ₹{mae:,.0f}")
    print(f"Test R²:   {r2:.4f}")
    print(f"Test MAPE: {mape*100:.2f}%")

    # Feature importance (top 15)
    importances = pd.Series(model.feature_importances_, index=X.columns)
    print("\nTop 15 feature importances:")
    print(importances.sort_values(ascending=False).head(15))

    # Persist model along with the exact feature columns it expects,
    # so app.py can align a new phone's spec dict to the same schema.
    os.makedirs("models", exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": X.columns.tolist(),
        "log_target": True,
    }
    with open("models/price_model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    print("\nSaved models/price_model.pkl")
    return artifact


if __name__ == "__main__":
    train()
