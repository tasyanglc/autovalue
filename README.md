# AutoValue

AutoValue is a used-vehicle valuation and automotive market intelligence dashboard
for the United States. It includes a React/Vite frontend and a FastAPI backend.

## Fitur

- Simulasi estimasi harga dan kategori harga kendaraan.
- Kurva estimasi berdasarkan usia dan jarak tempuh.
- Perbandingan dengan harga penawaran dan kendaraan serupa.
- Eksplorasi KPI, peta, dan grafik pasar dengan filter kendaraan, negara bagian,
  dan tahun produksi.

## Persyaratan

- Python 3.10 atau lebih baru.
- Node.js dan npm.
- Artefak model yang ada di `backend/models/`.

Model disimpan menggunakan scikit-learn 1.8.0. Versi tersebut dikunci di
`backend/requirements.txt` agar cocok dengan artefak model. `pyarrow` juga
diperlukan untuk membaca cache data `backend/data/listings_clean.pkl`.

## Menjalankan aplikasi di Windows

### Backend

Buka terminal dari direktori utama repositori, lalu:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Jalankan backend dari folder `backend`, karena modul aplikasi diimpor sebagai
`app.main`. API tersedia di `http://127.0.0.1:8000`; dokumentasi interaktif ada
di `http://127.0.0.1:8000/docs`.

### Frontend

Buka terminal kedua dari direktori utama repositori, lalu:

```powershell
cd frontend
npm install
npm run dev
```

Buka alamat lokal yang ditampilkan Vite (biasanya `http://localhost:5173`).
Backend mengizinkan koneksi frontend dari port 5173 dan 3000. Jika port 5173
sedang dipakai, hentikan server frontend lain agar Vite tidak berpindah ke port
yang belum diizinkan backend.

URL backend frontend dapat diganti dengan environment variable
`VITE_API_BASE_URL` (default: `http://localhost:8000/api`).

## Dataset dan model

Cache bersih `backend/data/listings_clean.pkl` digunakan untuk metadata dan
eksplorasi pasar. Jika cache tidak tersedia, aplikasi memerlukan dataset sumber
di `backend/data/vehicles.csv`. Dataset CSV tidak disertakan di repositori;
gunakan hanya dataset yang berhak Anda akses. File CSV tersebut diabaikan oleh
Git.

Model regresi dan klasifikasi tersedia di `backend/models/`. Jika artefak model
belum ada atau ingin melatih ulang, siapkan dataset CSV lalu jalankan dari
folder `backend`:

```powershell
python scripts/train_model.py
```

## Deployment

Frontend dan backend dideploy sebagai dua proyek Vercel terpisah dari
repositori yang sama.

### Backend

- Root Directory: `backend`
- Framework Preset: FastAPI
- Environment variables:
  - `FRONTEND_ORIGINS`: URL frontend, contoh `https://autovalue-steel.vercel.app`
    (pisahkan dengan koma jika lebih dari satu)
  - `VERCEL_SUPPORT_LARGE_FUNCTIONS`: `1`

Cek status API di `https://<domain-backend>/api/health`.

### Frontend

- Root Directory: `frontend`
- Environment variable `VITE_API_BASE_URL`: `https://<domain-backend>/api`

Setelah mengubah environment variable, lakukan redeploy.

## Endpoint utama

| Metode | Endpoint | Keterangan |
| --- | --- | --- |
| `GET` | `/api/health` | Status API dan ketersediaan model |
| `GET` | `/api/metadata` | Pilihan kendaraan untuk formulir dan filter |
| `POST` | `/api/simulate` | Estimasi harga, klasifikasi, dan analisis pembanding |
| `GET` | `/api/market-overview` | Statistik pasar dan data grafik |
| `GET` | `/api/model-info` | Informasi model |
| `POST` | `/api/predict` | Endpoint prediksi untuk kompatibilitas |

## Pemeriksaan

Dari folder `backend`, jalankan tes:

```powershell
python -m unittest discover -s tests
```

Dari folder `frontend`, buat build produksi:

```powershell
npm run build
```
