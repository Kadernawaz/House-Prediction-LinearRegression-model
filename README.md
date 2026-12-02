# House Price Prediction by Kader Nawaz

An interactive house-price estimator built with Python, scikit-learn, and Flask. Adjust eight property characteristics to see a predicted sale price, a changing architectural elevation, and a ledger showing exactly how each feature contributes to the difference from a reference home.

![House Price Prediction by Kader Nawaz showing property controls, an architectural elevation, and the estimated value in Indian rupees](preview.jpg)

## Try the estimator

**Quick preview.** Download and open `index.html` in a browser. When opened as a local file, the page calculates predictions using the trained model’s coefficients embedded in JavaScript.

**Run the full application.** Use Python 3.12 and run the following commands from the directory containing `app.py`. These commands use the virtual environment’s interpreter directly, so activation is optional.

**Windows**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open [the local app](http://127.0.0.1:5000/). Choose **Family home**, then increase the living area. The estimate updates as you move the slider. Scroll to **The valuation ledger** to see how much of the difference comes from floor area. When Flask serves the page, the browser requests each estimate from the Python model.

## Reading a valuation

- **Property profiles.** Townhouse, Family home, Country estate, and Grand manor provide editable starting points for all eight inputs.
- **Valuation panel.** The panel shows the estimate in Indian-number formatting, the price per square foot, and the percentage difference from a fixed reference home.
- **Feature ledger.** Each row multiplies the difference in one feature by its fitted coefficient. The eight contributions add up to the difference between the two predictions, before display rounding. These contributions explain the model’s arithmetic and do not establish a causal effect on sale prices.
- **INR display.** The notebook leaves the target currency unspecified. The interface uses an illustrative conversion of **₹95.18 per model price unit**, editable under **Model sheet**. Changing this setting changes the display only. The API always returns original model units.

## Model and evaluation

The training notebook fits an ordinary least-squares `LinearRegression` model to `SalePrice`. It removes the record ID, applies min–max scaling to the eight inputs and the target, and splits 300 practice records into 240 training and 60 test records using `random_state=40`.

| Held-out metric | Notebook result | Scale |
| --- | ---: | --- |
| R² | 0.9770 | Unitless |
| Mean absolute error | 0.02615 | Normalized sale price |
| Root mean squared error | 0.03103 | Normalized sale price |

The notebook fits its scaler on all 300 records before the split, so the preprocessing uses information about the held-out ranges. These figures describe one split of the practice dataset. The project has no independent evaluation on a separate housing market. Location, comparable sales, and current market conditions are outside the model.

The pickle contains the fitted regressor. Flask reconstructs the notebook’s scaling from the recorded minima and maxima, predicts in normalized space, and converts the result back using the training dataset’s sale-price range of **82,494–435,291**.

## Prediction API

`POST /api/estimate` accepts a JSON object with exactly eight integer fields. Bounds are inclusive and come from the notebook’s dataset.

| JSON field | Meaning | Accepted range |
| --- | --- | ---: |
| `OverallQual` | Overall material and finish quality | 1–10 |
| `GrLivArea` | Above-ground living area, sq ft | 504–3,998 |
| `GarageCars` | Garage capacity, cars | 0–3 |
| `TotalBsmtSF` | Total basement area, sq ft | 303–2,492 |
| `YearBuilt` | Original construction year | 1950–2023 |
| `FullBath` | Full bathrooms | 0–3 |
| `BedroomAbvGr` | Above-ground bedrooms | 1–5 |
| `LotArea` | Lot area, sq ft | 2,009–14,987 |

**Example request** using the Family home preset and Python’s standard library. Run it while Flask is serving the app.

```python
import json
from urllib.request import Request, urlopen

home = {
    "OverallQual": 7,
    "GrLivArea": 1800,
    "GarageCars": 2,
    "TotalBsmtSF": 1000,
    "YearBuilt": 2004,
    "FullBath": 2,
    "BedroomAbvGr": 3,
    "LotArea": 9000,
}
request = Request(
    "http://127.0.0.1:5000/api/estimate",
    data=json.dumps(home).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request) as response:
    print(json.load(response))
```

**Example response**

```json
{
  "estimate": 264608,
  "raw_estimate": 264608.1013636187
}
```

`estimate` is the rounded prediction. The interface converts `raw_estimate` before rounding for display, giving **₹2,51,85,399** at the default rate. The API returns `400` for malformed JSON or an incorrect set of fields, and `422` for a non-integer or out-of-range value. Both responses include an `error` message.

## Project files

| File | Role |
| --- | --- |
| `index.html` | Responsive interface, standalone predictor, architectural drawing, and valuation ledger |
| `app.py` | Flask routes, input validation, feature scaling, model loading, and prediction |
| `House Prediction Final.pkl` | Trained scikit-learn 1.6.1 regression model |
| `requirements.txt` | Python runtime dependencies |
| `preview.jpg` | Screenshot displayed in this README |

**Retraining.** The original notebook, `House_price_prediction_ML_model_.ipynb`, reads `house_prices_practice.csv`. Running the saved app requires neither file. To reproduce training, supply the original CSV and update the notebook’s CSV path. If you replace the model, update the backend’s model fingerprint and scaling bounds, then regenerate the frontend coefficients so the standalone estimate and ledger stay aligned with Flask.
