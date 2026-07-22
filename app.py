"""
app.py
-------
Flask app serving:
  - Price prediction (from user-entered specs)
  - Phone recommendation (similar phones by spec profile)
"""

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

from train_recommendation_model import recommend

app = Flask(__name__)

# ---- Load models once at startup ----
with open("price_model.pkl", "rb") as f:
    PRICE_ARTIFACT = pickle.load(f)

with open("recommendation.pkl", "rb") as f:
    REC_ARTIFACT = pickle.load(f)

PHONE_DF = REC_ARTIFACT["df"]
MODEL_NAMES = sorted(PHONE_DF["model"].unique().tolist())
BRANDS = sorted(PHONE_DF["brand_name"].unique().tolist())
PROCESSOR_BRANDS = sorted(PHONE_DF["processor_brand"].unique().tolist())
OS_OPTIONS = sorted(PHONE_DF["os"].unique().tolist())


# ---------------------------------------------------------------------
# Price prediction
# ---------------------------------------------------------------------
def build_price_input(form: dict) -> pd.DataFrame:
    """
    Take raw form values, compute the same derived features preprocess.py
    creates (resolution parsing, total_rear_camera_mp), one-hot encode
    categoricals, then align to the exact column order the model expects.
    """
    width, height = map(int, form["resolution"].split("x"))
    num_rear_cameras = int(form["num_rear_cameras"])

    raw = {
        "rating": float(form.get("rating", 80)),
        "has_5g": int(form.get("has_5g", 0)),
        "has_nfc": int(form.get("has_nfc", 0)),
        "has_ir_blaster": int(form.get("has_ir_blaster", 0)),
        "num_cores": float(form["num_cores"]),
        "processor_speed": float(form["processor_speed"]),
        "battery_capacity": float(form["battery_capacity"]),
        "fast_charging_available": int(form.get("fast_charging_available", 0)),
        "fast_charging": float(form.get("fast_charging", 0)),
        "ram_capacity": float(form["ram_capacity"]),
        "internal_memory": float(form["internal_memory"]),
        "screen_size": float(form["screen_size"]),
        "refresh_rate": int(form["refresh_rate"]),
        "num_rear_cameras": num_rear_cameras,
        "num_front_cameras": float(form.get("num_front_cameras", 1)),
        "primary_camera_rear": float(form["primary_camera_rear"]),
        "primary_camera_front": float(form.get("primary_camera_front", 16)),
        "extended_memory_available": int(form.get("extended_memory_available", 0)),
        "extended_upto": float(form.get("extended_upto", 0)),
        "resolution_width": width,
        "resolution_height": height,
        "total_pixels": width * height,
        "total_rear_camera_mp": float(form["primary_camera_rear"]) * num_rear_cameras,
        "brand_name": form["brand_name"],
        "processor_brand": form["processor_brand"],
        "os": form["os"],
    }

    X = pd.DataFrame([raw])
    cat_cols = ["brand_name", "processor_brand", "os"]
    X = pd.get_dummies(X, columns=cat_cols, prefix=cat_cols)

    # Align to the model's exact training columns; fill anything missing
    # (e.g. a brand/processor/os dummy not present in this single row) with 0
    X = X.reindex(columns=PRICE_ARTIFACT["feature_columns"], fill_value=0)
    return X


def predict_price(form: dict) -> float:
    X = build_price_input(form)
    model = PRICE_ARTIFACT["model"]
    pred_log = model.predict(X)[0]
    if PRICE_ARTIFACT.get("log_target"):
        return float(np.expm1(pred_log))
    return float(pred_log)


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictor", methods=["GET", "POST"])
def predictor():
    predicted_price = None
    error = None

    if request.method == "POST":
        try:
            predicted_price = round(predict_price(request.form), -2)  # round to nearest 100
        except (KeyError, ValueError) as e:
            error = f"Please fill in all required fields correctly. ({e})"

    return render_template(
        "predictor.html",
        brands=BRANDS,
        processor_brands=PROCESSOR_BRANDS,
        os_options=OS_OPTIONS,
        predicted_price=predicted_price,
        error=error,
    )


@app.route("/recommend", methods=["GET", "POST"])
def recommend_route():
    results = None
    error = None
    selected_model = None

    if request.method == "POST":
        selected_model = request.form.get("model_name")
        try:
            top_n = int(request.form.get("top_n", 5))
            results = recommend(selected_model, REC_ARTIFACT, top_n=top_n).to_dict(orient="records")
        except ValueError as e:
            error = str(e)

    return render_template(
        "recommend.html",
        model_names=MODEL_NAMES,
        selected_model=selected_model,
        results=results,
        error=error,
    )


@app.route("/compare", methods=["GET", "POST"])
def compare():
    phones = None
    error = None

    if request.method == "POST":
        model_a = request.form.get("model_a")
        model_b = request.form.get("model_b")
        try:
            rows = PHONE_DF[PHONE_DF["model"].isin([model_a, model_b])]
            phones = rows.to_dict(orient="records")
        except Exception as e:
            error = str(e)

    return render_template(
        "compare.html",
        model_names=MODEL_NAMES,
        phones=phones,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
