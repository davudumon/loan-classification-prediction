# Dashboard Prediksi Persetujuan Pinjaman

Dashboard Flask untuk memprediksi status persetujuan pinjaman menggunakan dataset Kelompok 6.

## Menjalankan

```powershell
cd flask_tugas\loan_dashboard
..\..\.venv\Scripts\python.exe app.py
```

Buka `http://127.0.0.1:5000`.

## Melatih Ulang Model

```powershell
..\..\.venv\Scripts\python.exe train_model.py
```

File `loan_model.joblib` adalah model terbaik dan `model_metrics.json` berisi hasil evaluasi seluruh model.
