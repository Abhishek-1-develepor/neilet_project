"""
train_recommendation_model.py
-------------------------------
Builds a content-based recommendation model: given a phone (by model name),
find the most similar phones based on spec profile (not just price).

Usage:
    python train_recommendation_model.py
Produces:
    models/recommendation.pkl
        dict with:
          - 'nn_model'        : fitted sklearn NearestNeighbors
          - 'scaler'          : fitted StandardScaler
          - 'feature_columns' : list of columns used for similarity
          - 'df'              : cleaned dataframe (indexed 0..n-1), for
                                 looking up display info (brand, model, price...)
"""

import pandas as pd
import pickle
import os

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from preprocess import load_and_clean

# Specs that define phone "similarity" - deliberately excludes price
# (this is a spec-similarity recommender, not a "similarly priced" one;
# price is returned alongside results but doesn't drive the matching).
SIMILARITY_FEATURES = [
    "has_5g",
    "has_nfc",
    "has_ir_blaster",
    "num_cores",
    "processor_speed",
    "battery_capacity",
    "fast_charging",
    "ram_capacity",
    "internal_memory",
    "screen_size",
    "refresh_rate",
    "total_pixels",
    "num_rear_cameras",
    "num_front_cameras",
    "primary_camera_rear",
    "primary_camera_front",
    "extended_memory_available",
]


def build():
    df = load_and_clean("data/smartphone_cleaned_v5.csv", encode=False)
    df = df.reset_index(drop=True)

    X = df[SIMILARITY_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # k=11 so we can return 10 neighbors excluding the phone itself
    nn_model = NearestNeighbors(n_neighbors=11, metric="euclidean")
    nn_model.fit(X_scaled)

    os.makedirs("models", exist_ok=True)
    artifact = {
        "nn_model": nn_model,
        "scaler": scaler,
        "feature_columns": SIMILARITY_FEATURES,
        "df": df,  # keep full cleaned df for display (brand, model, price, rating...)
    }
    with open("models/recommendation.pkl", "wb") as f:
        pickle.dump(artifact, f)

    print(f"Saved models/recommendation.pkl  ({len(df)} phones indexed)")
    return artifact


def recommend(model_name: str, artifact: dict, top_n: int = 5) -> pd.DataFrame:
    """
    Look up a phone by its exact 'model' string and return the top_n
    most similar phones (by spec profile), excluding itself.
    """
    df = artifact["df"]
    matches = df.index[df["model"] == model_name].tolist()
    if not matches:
        raise ValueError(f"Model '{model_name}' not found in dataset.")

    idx = matches[0]
    X = df[artifact["feature_columns"]]
    X_scaled = artifact["scaler"].transform(X)

    distances, indices = artifact["nn_model"].kneighbors(
        X_scaled[idx].reshape(1, -1)
    )

    # First result is always the phone itself (distance 0) - drop it
    result_idx = [i for i in indices[0] if i != idx][:top_n]

    display_cols = [
        "brand_name", "model", "price", "rating",
        "ram_capacity", "internal_memory", "battery_capacity",
        "primary_camera_rear", "screen_size",
    ]
    return df.loc[result_idx, display_cols].reset_index(drop=True)


if __name__ == "__main__":
    artifact = build()

    # quick sanity check
    sample_model = artifact["df"].loc[0, "model"]
    print(f"\nSample recommendation for: {sample_model}")
    print(recommend(sample_model, artifact, top_n=5))
