import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.route("/")
def index():
    return render_template(
        "index.html",
        metrics=metrics,
        results=metrics["results"],
        best_model=metrics["best_model"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    def number(field, default):
        value = request.form.get(field)
        return default if value in (None, "") else float(value)

    data = pd.DataFrame([{
        "Gender": request.form.get("Gender", "Male"),
        "Married": request.form.get("Married", "Yes"),
        "Dependents": request.form.get("Dependents", "0"),
        "Education": request.form.get("Education", "Graduate"),
        "Self_Employed": request.form.get("Self_Employed", "No"),
        "ApplicantIncome": number("ApplicantIncome", 5000),
        "CoapplicantIncome": number("CoapplicantIncome", 0),
        "LoanAmount": number("LoanAmount", 120),
        "Loan_Amount_Term": number("Loan_Amount_Term", 360),
        "Credit_History": number("Credit_History", 1),
        "Property_Area": request.form.get("Property_Area", "Semiurban"),
    }])

    probability = float(model.predict_proba(data)[0][1])
    prediction = int(probability >= 0.5)
    return jsonify({
        "decision": "Diterima" if prediction == 1 else "Ditolak",
        "status_code": "Y" if prediction == 1 else "N",
        "probability": round(probability * 100, 2),
    })


@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
