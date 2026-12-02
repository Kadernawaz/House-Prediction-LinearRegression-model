"""Run with Python 3.12 after installing requirements.txt."""
import hashlib
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8192

# Exact MinMaxScaler training bounds from the notebook's df.describe() output.
BOUNDS = {
    "OverallQual": (1, 10),
    "GrLivArea": (504, 3998),
    "GarageCars": (0, 3),
    "TotalBsmtSF": (303, 2492),
    "YearBuilt": (1950, 2023),
    "FullBath": (0, 3),
    "BedroomAbvGr": (1, 5),
    "LotArea": (2009, 14987),
}
PRICE_MIN, PRICE_MAX = 82494, 435291
model_bytes = (BASE / "House Prediction Final.pkl").read_bytes()
if hashlib.sha256(model_bytes).hexdigest() != "ce03bb40a77a741b4f7b5f8c223c99e0b5b8c52c43e189970f14b9788f87e869":
    raise RuntimeError("The model file does not match the supplied training artifact.")
model = pickle.loads(model_bytes)
if list(model.feature_names_in_) != list(BOUNDS):
    raise RuntimeError("Model features do not match the notebook schema.")


@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.post("/api/estimate")
def estimate():
    values = request.get_json(silent=True)
    if not isinstance(values, dict) or values.keys() != BOUNDS.keys():
        return jsonify(error="Submit all eight property details."), 400
    normalized = {}
    for name, (low, high) in BOUNDS.items():
        value = values[name]
        if type(value) is not int or not low <= value <= high:
            return jsonify(error=f"{name} must be a whole number from {low} to {high}."), 422
        normalized[name] = (value - low) / (high - low)
    scaled_price = model.predict(pd.DataFrame([normalized]))[0]
    price = float(PRICE_MIN + scaled_price * (PRICE_MAX - PRICE_MIN))
    return jsonify(estimate=round(price), raw_estimate=price)


if __name__ == "__main__":
    app.run()
