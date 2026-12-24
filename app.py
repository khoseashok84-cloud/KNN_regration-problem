"""House price prediction web app (Flask + scikit-learn KNN), ready for Render."""
import logging
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("house-price")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knnregrassion.pkl"

# name, label, min, max, step, default (ranges come from the training data)
FIELDS = [
    ("Square_Footage", "Square footage (sq ft)", 503, 4999, 1, 2850),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 1987),
    ("Lot_Size", "Lot size", 0.5, 5.0, 0.01, 2.8),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighborhood quality (1-10)", 1, 10, 1, 6),
]


def load_model():
    # Only load pickle files you created yourself: unpickling can run code.
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    expected = [field[0] for field in FIELDS]
    if list(model.feature_names_in_) != expected:
        raise RuntimeError("Model features do not match the app's FIELDS")
    log.info("Model loaded from %s", MODEL_PATH.name)
    return model


model = load_model()  # fail fast at startup if the model is broken
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


def parse_input(data):
    """Validate the input dict. Returns (values, errors)."""
    values, errors = {}, {}
    for name, label, low, high, step, _ in FIELDS:
        try:
            number = float(data.get(name, ""))
        except (TypeError, ValueError):
            errors[name] = f"{label}: enter a number."
            continue
        if not low <= number <= high:  # also rejects NaN and infinity
            errors[name] = f"{label}: must be between {low} and {high}."
        elif step == 1 and not number.is_integer():
            errors[name] = f"{label}: must be a whole number."
        else:
            values[name] = number
    return values, errors


def predict(values):
    frame = pd.DataFrame([values], columns=[field[0] for field in FIELDS])
    price = float(model.predict(frame)[0])
    _, idx = model.kneighbors(frame)
    nearby = model._y[idx[0]]  # prices of the similar training homes
    return {"price": price, "low": float(nearby.min()), "high": float(nearby.max()),
            "neighbors": len(nearby)}


@app.get("/")
def home():
    return render_template_string(PAGE, fields=FIELDS)


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    values, errors = parse_input(data)
    if errors:
        return jsonify(error=" ".join(errors.values()), fields=errors), 422
    try:
        return jsonify(predict(values))
    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server logs."), 500


@app.get("/health")
def health():
    return jsonify(status="ok")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimator</title>
<style>
  :root{--bg:#f3f1ec;--card:#fff;--ink:#16231f;--muted:#66756f;--accent:#0f6b52;--line:#dfe3df}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
  main{max-width:980px;margin:0 auto;padding:40px 16px}
  h1{font:600 2.2rem/1.15 Georgia,serif;margin:0 0 8px}
  p{color:var(--muted);margin:0 0 24px}
  .layout{display:grid;grid-template-columns:1.6fr 1fr;gap:20px;align-items:start}
  form,aside{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:24px}
  .field{margin-bottom:18px}
  .row{display:flex;justify-content:space-between;align-items:center;gap:12px}
  input[type=number]{width:110px;padding:6px 10px;border:1px solid var(--line);border-radius:8px;font:inherit}
  input[type=range]{width:100%;accent-color:var(--accent)}
  button{width:100%;padding:14px;border:0;border-radius:10px;background:var(--accent);color:#fff;font:600 1rem system-ui;cursor:pointer}
  button:disabled{opacity:.6;cursor:wait}
  aside{position:sticky;top:20px;background:var(--ink);color:#fff}
  aside p{color:#b9c8c2;margin:0}
  #price{font:600 2.6rem Georgia,serif;margin:8px 0}
  #error{color:#ffb4a8;margin-top:12px}
  input:focus-visible,button:focus-visible{outline:3px solid #e0a43b;outline-offset:2px}
  @media(max-width:760px){.layout{grid-template-columns:1fr}aside{position:static}}
</style>
</head>
<body>
<main>
  <h1>House price estimator</h1>
  <p>Enter the home's details to get an estimate from a K-nearest neighbours model.</p>
  <div class="layout">
    <form id="form">
      {% for name, label, low, high, step, default in fields %}
      <div class="field">
        <div class="row">
          <label for="{{ name }}">{{ label }}</label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ default }}" required>
        </div>
        <input type="range" data-for="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ default }}" aria-label="{{ label }} slider">
      </div>
      {% endfor %}
      <button id="button">Estimate price</button>
    </form>
    <aside aria-live="polite">
      <p>Estimated price</p>
      <div id="price">—</div>
      <p id="range">Fill in the details and press Estimate.</p>
      <div id="error" role="alert"></div>
    </aside>
  </div>
</main>
<script>
  const form = document.getElementById("form");
  const el = id => document.getElementById(id);
  const money = n => Math.round(n).toLocaleString("en-US");

  document.querySelectorAll("input[type=range]").forEach(slider => {
    const box = el(slider.dataset.for);
    slider.addEventListener("input", () => box.value = slider.value);
    box.addEventListener("input", () => slider.value = box.value);
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    el("button").disabled = true;
    el("error").textContent = "";
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(Object.fromEntries(new FormData(form)))
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      el("price").textContent = money(result.price);
      el("range").textContent = `The ${result.neighbors} most similar homes sold for ${money(result.low)} to ${money(result.high)}.`;
    } catch (error) {
      el("price").textContent = "—";
      el("range").textContent = "";
      el("error").textContent = error.message;
    } finally {
      el("button").disabled = false;
    }
  });
</script>
</body>
</html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))