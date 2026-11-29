"""
Speech Emotion Recognition - Streamlit App
Pipeline (identik dengan notebook W13ADS.ipynb):
Upload Audio -> Preprocessing -> Feature Extraction (206 fitur) -> Model -> Emosi + Confidence
"""
import os
import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi & path (relative terhadap lokasi app.py)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ser_model_pipeline.joblib"
ENCODER_PATH = BASE_DIR / "ser_label_encoder.joblib"

SR = 22050  # sama dengan notebook
N_FEATURES = 206
SUPPORTED_EXT = ["wav", "mp3"]

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="centered")


# ----------------------------------------------------------------------------
# Preprocessing & Feature Extraction (disalin dari notebook, TIDAK diubah)
# ----------------------------------------------------------------------------
def preprocess_audio(y):
    """Potong keheningan awal/akhir dan normalisasi amplitudo agar tahan beda volume mic."""
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    # Guardrail jika audio terlalu pendek setelah trimming
    if len(y_trim) < 2048:
        y_trim = y
    max_val = np.max(np.abs(y_trim))
    if max_val > 0:
        y_trim = y_trim / max_val
    return y_trim


def extract_features(y, sr=SR):
    """Ekstrak 206 fitur akustik tabular dari sinyal audio."""
    y = preprocess_audio(y)
    feats = []

    # 1. MFCC (40 koefisien -> mean & std = 80 fitur)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feats.extend(np.mean(mfcc, axis=1))
    feats.extend(np.std(mfcc, axis=1))

    # 2. Delta MFCC (perubahan spektrum antar waktu -> mean & std = 80 fitur)
    mfcc_delta = librosa.feature.delta(mfcc)
    feats.extend(np.mean(mfcc_delta, axis=1))
    feats.extend(np.std(mfcc_delta, axis=1))

    # 3. Chroma STFT (karakter nada/pitch -> 12 mean & 12 std = 24 fitur)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats.extend(np.mean(chroma, axis=1))
    feats.extend(np.std(chroma, axis=1))

    # 4. Spectral Contrast (7 mean & 7 std = 14 fitur)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    feats.extend(np.mean(contrast, axis=1))
    feats.extend(np.std(contrast, axis=1))

    # 5. Zero Crossing Rate (2 fitur)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    feats.extend([np.mean(zcr), np.std(zcr)])

    # 6. RMS Energy (2 fitur)
    rms = librosa.feature.rms(y=y)
    feats.extend([np.mean(rms), np.std(rms)])

    # 7. Spectral Centroid (2 fitur)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats.extend([np.mean(centroid), np.std(centroid)])

    # 8. Spectral Rolloff (2 fitur)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats.extend([np.mean(rolloff), np.std(rolloff)])

    return np.array(feats, dtype=np.float32)


# ----------------------------------------------------------------------------
# Helper
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    """Load pipeline & label encoder. Return (model, encoder, error_message)."""
    if not MODEL_PATH.exists():
        return None, None, f"File model tidak ditemukan: `{MODEL_PATH.name}`. Pastikan file berada satu folder dengan app.py."
    if not ENCODER_PATH.exists():
        return None, None, f"File label encoder tidak ditemukan: `{ENCODER_PATH.name}`. Pastikan file berada satu folder dengan app.py."
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        return None, None, f"Gagal memuat model: {e}"
    try:
        encoder = joblib.load(ENCODER_PATH)
    except Exception as e:
        return None, None, f"Gagal memuat label encoder: {e}"
    return model, encoder, None


def load_audio(uploaded_file):
    """Baca audio upload dengan librosa.load(sr=22050) seperti di notebook."""
    suffix = Path(uploaded_file.name).suffix.lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        y, sr = librosa.load(tmp_path, sr=SR)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
    return y, sr


def get_classifier_name(model):
    """Nama classifier terakhir pada pipeline."""
    if hasattr(model, "steps"):
        return type(model.steps[-1][1]).__name__
    return type(model).__name__


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🎙️ Speech Emotion Recognition")
st.write("Aplikasi untuk mengenali emosi dari rekaman suara menggunakan machine learning.")

model, label_encoder, load_error = load_artifacts()
if load_error:
    st.error(load_error)
    st.stop()

with st.container(border=True):
    st.markdown("### 🗣️ Apa yang harus diucapkan?")
    st.markdown(
        "Model ini dilatih dengan dataset **RAVDESS**, yang hanya berisi **2 kalimat bahasa Inggris**. "
        "Agar hasil prediksi paling akurat, rekam suara kamu dengan mengucapkan **salah satu** kalimat berikut:"
    )
    st.markdown(
        """
1. **"Kids are talking by the door"**
2. **"Dogs are sitting by the door"**
"""
    )
    st.markdown(
        "Ucapkan kalimat tersebut dengan **emosi** yang ingin diuji: "
        "*neutral, calm, happy, sad, angry, fearful, disgust,* atau *surprised*."
    )
    st.markdown("**Tips rekaman:**")
    st.markdown(
        """
- Rekam di tempat **tenang**, tanpa musik atau suara latar.
- Ucapkan **hanya satu kalimat** (sekitar 2–4 detik), jangan ada ucapan tambahan.
- Tunjukkan emosi dengan **jelas** (nada dan intonasi), seperti akting.
- Gunakan bahasa **Inggris** sesuai kalimat di atas.
- Format file: **.wav** (disarankan) atau **.mp3**.
"""
    )
    st.caption(
        "Kalimat lain atau bahasa lain tetap bisa diproses, tetapi hasilnya kemungkinan kurang akurat "
        "karena di luar data yang dipelajari model."
    )

uploaded = st.file_uploader("Upload file audio (.wav / .mp3)", type=SUPPORTED_EXT)

if uploaded is None:
    st.info("Silakan upload file audio terlebih dahulu.")
else:
    ext = Path(uploaded.name).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_EXT:
        st.error(f"Format file `.{ext}` tidak didukung. Gunakan file .wav atau .mp3.")
    else:
        st.audio(uploaded.getvalue(), format=f"audio/{'mpeg' if ext == 'mp3' else 'wav'}")

        if st.button("Predict Emotion", type="primary"):
            # 1) Baca audio
            try:
                with st.spinner("Membaca audio..."):
                    y, sr = load_audio(uploaded)
                if y is None or len(y) == 0:
                    raise ValueError("Audio kosong.")
            except Exception as e:
                st.error(f"File audio tidak dapat dibaca. Pastikan file valid dan tidak rusak. Detail: {e}")
                st.stop()

            # 2) Ekstraksi fitur (preprocessing dilakukan di dalam extract_features)
            try:
                with st.spinner("Mengekstrak fitur audio..."):
                    features = extract_features(y, sr)
                if features.shape[0] != N_FEATURES:
                    raise ValueError(f"Jumlah fitur {features.shape[0]}, seharusnya {N_FEATURES}.")
                if not np.all(np.isfinite(features)):
                    raise ValueError("Fitur mengandung nilai NaN/Inf (audio mungkin hening atau terlalu pendek).")
            except Exception as e:
                st.error(f"Ekstraksi fitur gagal. Detail: {e}")
                st.stop()

            # 3) Prediksi (tanpa fit ulang; pipeline sudah berisi StandardScaler + classifier)
            try:
                X = features.reshape(1, -1)
                pred_idx = model.predict(X)
                emotion = str(label_encoder.inverse_transform(pred_idx)[0])

                probs = None
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0]
                    class_names = label_encoder.inverse_transform(np.asarray(model.classes_).astype(int))
                    probs = {str(c): float(p) for c, p in zip(class_names, proba)}
            except Exception as e:
                st.error(f"Prediksi gagal. Detail: {e}")
                st.stop()

            # 4) Tampilkan hasil
            st.subheader("Predicted Emotion")
            st.markdown(f"## {emotion.upper()}")
            if probs is not None:
                st.markdown(f"**Confidence: {probs[emotion] * 100:.2f}%**")

                sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
                st.markdown("#### Probability per Emotion")
                st.table(
                    {
                        "Emotion": [k.capitalize() for k, _ in sorted_probs],
                        "Probability": [f"{v * 100:.2f}%" for _, v in sorted_probs],
                    }
                )
                st.bar_chart({k.capitalize(): v for k, v in sorted_probs}, y_label="Probability")
            else:
                st.caption("Model tidak menyediakan predict_proba(), sehingga confidence tidak ditampilkan.")

st.divider()

with st.expander("ℹ️ Model Information", expanded=True):
    st.markdown(
        f"""
- **Dataset:** RAVDESS
- **Feature extraction:** MFCC + Delta MFCC + Chroma + Spectral Contrast + ZCR + RMS + Spectral Centroid + Spectral Rolloff
- **Number of features:** {N_FEATURES}
- **Classifier:** {get_classifier_name(model)} (dalam Pipeline bersama StandardScaler)
- **Sampling rate:** {SR} Hz
- **Kelas emosi:** {", ".join(str(c) for c in label_encoder.classes_)}
- **Performa pada test set (aktor tidak dikenal, dari notebook):** Accuracy 57.08%, Macro F1 55.31%

Model digunakan untuk mengenali **8 kategori emosi** dari audio: neutral, calm, happy, sad, angry, fearful, disgust, dan surprised.
"""
    )
    st.caption(
        "Catatan: model dilatih pada data akting RAVDESS (bahasa Inggris, studio), "
        "sehingga akurasi pada rekaman lain bisa lebih rendah."
    )

st.caption(
    "Kelompok: Gregorius Sebastian Maitimo (5003241100) • "
    "Nazhira Alifa Prasetya (5003241052) • Najwa Nurhabiba (5003241085)"
)
