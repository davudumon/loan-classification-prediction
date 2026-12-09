import pytest

from app import app

STRONG = {
    "Gender": "Male", "Married": "Yes", "Dependents": "0", "Education": "Graduate",
    "Self_Employed": "No", "ApplicantIncome": "6000", "CoapplicantIncome": "2000",
    "LoanAmount": "120", "Loan_Amount_Term": "360", "Credit_History": "1", "Property_Area": "Semiurban",
}
WEAK = {**STRONG, "Married": "No", "Dependents": "3+", "Education": "Not Graduate", "Self_Employed": "Yes",
        "ApplicantIncome": "2000", "CoapplicantIncome": "0", "LoanAmount": "300",
        "Loan_Amount_Term": "180", "Credit_History": "0", "Property_Area": "Rural"}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_dashboard_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Prediksi Persetujuan Pinjaman" in response.data


def test_metrics(client):
    data = client.get("/api/metrics").get_json()
    assert data["best_model"] == "SVM"
    assert len(data["results"]) == 5


def test_predict_strong_and_weak_profiles(client):
    strong = client.post("/predict", data=STRONG).get_json()
    weak = client.post("/predict", data=WEAK).get_json()
    assert strong["status_code"] == "Y"
    assert weak["status_code"] == "N"
    assert 0 <= weak["probability"] < 50 <= strong["probability"] <= 100


def test_analyze_payload(client):
    data = client.post("/analyze", data=WEAK).get_json()
    assert set(data) == {"probability", "status_code", "curve", "suggestions", "models"}
    assert len(data["curve"]) == 70
    assert len(data["models"]) == 5
    assert data["suggestions"], "a rejected applicant should get at least one suggestion"


def test_analyze_rejects_bad_number(client):
    response = client.post("/analyze", data={**STRONG, "ApplicantIncome": "abc"})
    assert response.status_code == 400
