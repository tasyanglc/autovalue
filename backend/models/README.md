# Model valuasi mobil bekas

Backend memuat artefak `model_regresi.pkl` dari folder ini. Dataset sumber tersedia di
`backend/data/vehicles.csv`.

Berkas CSV tidak disertakan di repositori karena memuat informasi kontak dan lokasi pada
iklan. Untuk menjalankan API setelah mengkloning repositori, tempatkan dataset yang telah
diotorisasi pada `backend/data/vehicles.csv`.

Jika artefak model belum tersedia, jalankan perintah berikut dari folder `backend` untuk
melatih model dan membuat artefak tersebut:

```powershell
python scripts/train_model.py
```

Skrip menerapkan tahapan pembersihan data dan melatih model MLP, lalu menyimpan
`model_regresi.pkl` di folder ini. Model yang tersedia saat ini dilatih menggunakan dataset
lokal.

Jalankan layanan API dari folder `backend`:

```powershell
python -m uvicorn app.main:app --reload
```

Endpoint API:

- `GET /api/metadata` menyediakan pilihan formulir dan filter berdasarkan dataset.
- `POST /api/simulate` menghitung valuasi, kurva sensitivitas, dan kendaraan pembanding.
- `GET /api/market-overview` menyediakan KPI dan agregasi untuk Eksplorasi Pasar. Filter:
  `manufacturer`, `state`, `min_year`, `max_year`, dan `body_type`.
- `GET /api/health`, `GET /api/model-info`, dan `POST /api/predict` tetap tersedia untuk
  menjaga kompatibilitas.

Jika artefak model belum tersedia, endpoint simulasi mengembalikan HTTP 503 dengan petunjuk
untuk menjalankan skrip pelatihan. Metadata dan Eksplorasi Pasar tetap dapat digunakan
langsung dari dataset.
