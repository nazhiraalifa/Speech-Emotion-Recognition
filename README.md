# 🎙️ Speech Emotion Recognition (RAVDESS)

Aplikasi Streamlit untuk mengenali emosi dari rekaman suara menggunakan machine learning.

**Alur:** Upload Audio → Preprocessing → Feature Extraction (206 fitur) → Model Prediction → Emosi + Confidence

## Anggota Kelompok
| Nama | NRP |
|---|---|
| Gregorius Sebastian Maitimo | 5003241100 |
| Nazhira Alifa Prasetya | 5003241052 |
| Najwa Nurhabiba | 5003241085 |

## Cara Menggunakan
Model dilatih dengan RAVDESS yang hanya memiliki 2 kalimat bahasa Inggris. Rekam suara dengan salah satu kalimat berikut:
1. "Kids are talking by the door"
2. "Dogs are sitting by the door"

Ucapkan dengan salah satu emosi (neutral, calm, happy, sad, angry, fearful, disgust, surprised) di tempat tenang, lalu upload file `.wav` atau `.mp3`.

## Detail Model
- **Dataset:** RAVDESS (hanya untuk training di notebook, tidak dipakai di aplikasi)
- **Kelas (8):** angry, calm, disgust, fearful, happy, neutral, sad, surprised
- **Classifier:** MLPClassifier (256, 128) dalam `Pipeline` bersama `StandardScaler` (model terbaik berdasarkan Macro F1 di notebook)
- **Performa test set (aktor 21–24):** Accuracy 57.08%, Macro F1 55.31%

### Preprocessing
- Sampling rate 22.050 Hz
- `librosa.effects.trim(top_db=25)`; jika hasil < 2048 sample, pakai audio asli
- Normalisasi dengan nilai maksimum absolut (jika > 0)

### 206 Fitur (urutan sama dengan training)
| Fitur | Jumlah |
|---|---:|
| MFCC (40) mean + std | 80 |
| Delta MFCC (40) mean + std | 80 |
| Chroma STFT (12) mean + std | 24 |
| Spectral Contrast (7) mean + std | 14 |
| Zero Crossing Rate mean + std | 2 |
| RMS Energy mean + std | 2 |
| Spectral Centroid mean + std | 2 |
| Spectral Rolloff mean + std | 2 |
| **Total** | **206** |

## Struktur Project
```text
speech-emotion-recognition/
├── app.py
├── ser_model_pipeline.joblib
├── ser_label_encoder.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

## Menjalankan Lokal
```bash
python -m venv venv
# Windows: venv\Scripts\activate   |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Buka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud
1. Push project ke GitHub (repository publik atau private yang sudah dihubungkan).
2. Buka https://share.streamlit.io → **Create app** → pilih repository, branch `main`, main file `app.py`.
3. Di **Advanced settings**, pilih Python **3.12** (atau 3.11).
4. Klik **Deploy**.

## Catatan
- `scikit-learn` di-pin ke `1.6.1` karena model di-training dengan versi tersebut.
- Model dilatih pada data akting berbahasa Inggris; akurasi pada rekaman lain bisa lebih rendah.
- Jika file `.mp3` gagal terbaca di server, tambahkan file `packages.txt` berisi `ffmpeg`.
