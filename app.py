import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"
ALL_MODELS_PATH = BASE_DIR / "all_models.joblib"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
all_models = joblib.load(ALL_MODELS_PATH) if ALL_MODELS_PATH.exists() else {}

LOAN_STEPS = list(range(10, 701, 10))  # LoanAmount in thousands, dataset max is 700
COAPPLICANT_STEPS = list(range(500, 20001, 500))
TERMS = [360, 300, 240, 180, 120, 84, 60, 36, 12]


@app.route("/")
def index():
    return render_template(
        "index.html",
        metrics=metrics,
        results=metrics["results"],
        best_model=metrics["best_model"],
    )


def applicant_from_form():
    def number(field, default):
        value = request.form.get(field)
        return default if value in (None, "") else float(value)

    return {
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
    }


def variants(applicant, field, values):
    return pd.DataFrame([{**applicant, field: value} for value in values])


@app.route("/predict", methods=["POST"])
def predict():
    data = pd.DataFrame([applicant_from_form()])

    probability = float(model.predict_proba(data)[0][1])
    prediction = int(probability >= 0.5)
    return jsonify({
        "decision": "Diterima" if prediction == 1 else "Ditolak",
        "status_code": "Y" if prediction == 1 else "N",
        "probability": round(probability * 100, 2),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        applicant = applicant_from_form()
    except ValueError:
        return jsonify({"error": "Nilai angka tidak valid"}), 400

    probability = float(model.predict_proba(pd.DataFrame([applicant]))[0][1])

    curve = model.predict_proba(variants(applicant, "LoanAmount", LOAN_STEPS))[:, 1]
    curve_points = [{"amount": a, "probability": round(float(p) * 100, 2)} for a, p in zip(LOAN_STEPS, curve)]

    # each suggestion changes one field and keeps the rest of the applicant as is
    suggestions = []
    if probability < 0.5:
        if applicant["Credit_History"] == 0:
            p = float(model.predict_proba(variants(applicant, "Credit_History", [1]))[0][1])
            if p >= 0.5:
                suggestions.append({"field": "Credit_History", "value": 1, "probability": round(p * 100, 2)})
        lower = [pt for pt in curve_points if pt["amount"] < applicant["LoanAmount"] and pt["probability"] >= 50]
        if lower:
            best = max(lower, key=lambda pt: pt["amount"])
            suggestions.append({"field": "LoanAmount", "value": best["amount"], "probability": best["probability"]})
        co = model.predict_proba(variants(applicant, "CoapplicantIncome", COAPPLICANT_STEPS))[:, 1]
        for value, p in zip(COAPPLICANT_STEPS, co):
            if value > applicant["CoapplicantIncome"] and p >= 0.5:
                suggestions.append({"field": "CoapplicantIncome", "value": value, "probability": round(float(p) * 100, 2)})
                break
        terms = model.predict_proba(variants(applicant, "Loan_Amount_Term", TERMS))[:, 1]
        passing = [(t, p) for t, p in zip(TERMS, terms) if t != applicant["Loan_Amount_Term"] and p >= 0.5]
        if passing:
            t, p = max(passing, key=lambda item: item[1])
            suggestions.append({"field": "Loan_Amount_Term", "value": t, "probability": round(float(p) * 100, 2)})

    row = pd.DataFrame([applicant])
    comparison = [
        {"model": name, "probability": round(float(m.predict_proba(row)[0][1]) * 100, 2)}
        for name, m in all_models.items()
    ]

    return jsonify({
        "probability": round(probability * 100, 2),
        "status_code": "Y" if probability >= 0.5 else "N",
        "curve": curve_points,
        "suggestions": suggestions,
        "models": comparison,
    })


@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
