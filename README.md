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

## CI/CD

1. Setiap push ke `main` menjalankan GitHub Actions (`.github/workflows/ci.yml`):
   tes `pytest` untuk semua route, lalu build image Docker dan cek container menjawab.
2. Di VPS, `deploy/loan-autodeploy.timer` menjalankan `deploy/auto-deploy.sh` tiap 2 menit.
   Script itu hanya deploy kalau ada commit baru di `main` **dan** semua check CI-nya lulus,
   lalu `docker compose up -d --build`. Kalau container baru tidak menjawab, otomatis rollback.

Log deploy: `journalctl -u loan-autodeploy -n 20`
