import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
import time

# ----------------------------------------------------------------------
# FUNGSI UNTUK MEMBERSIHKAN TEKS (HARUS SAMA PERSIS DENGAN TRAINING)
# ----------------------------------------------------------------------
def bersihkan_teks(teks):
    if not isinstance(teks, str): return ""
    try:
        stop_words = set(stopwords.words('indonesian'))
    except LookupError:
        # Ini hanya di-download sekali jika belum ada
        nltk.download('stopwords')
        stop_words = set(stopwords.words('indonesian'))

    teks = teks.lower()  # 1. Ubah jadi huruf kecil
    teks = re.sub(r'http\S+|www\S+', '', teks)  # 2. Hapus URL
    teks = re.sub(r'[^a-z\s]', '', teks)  # 3. Hapus non-alfabet

    # 4. Hapus stopwords
    kata_kata = teks.split()
    kata_kata_bersih = [kata for kata in kata_kata if kata not in stop_words]
    teks_bersih = ' '.join(kata_kata_bersih)

    return teks_bersih

# ----------------------------------------------------------------------
# FUNGSI UNTUK LOAD MODEL (DENGAN CACHING AGAR CEPAT)
# ----------------------------------------------------------------------
# @st.cache_resource akan menyimpan model di memori
# jadi tidak perlu di-load ulang setiap kali ada yang klik tombol
@st.cache_resource
def load_model_and_vectorizer():
    print("Memuat model dan vectorizer...") # Ini hanya akan muncul sekali di terminal
    try:
        model = joblib.load('model_hoax.joblib')
        vectorizer = joblib.load('vectorizer_hoax.joblib')
        return model, vectorizer
    except FileNotFoundError:
        return None, None

# Muat model saat aplikasi pertama kali dijalankan
model, vectorizer = load_model_and_vectorizer()

# ----------------------------------------------------------------------
# TAMPILAN (UI) APLIKASI WEB ANDA
# ----------------------------------------------------------------------

# Set judul tab browser dan ikon
st.set_page_config(page_title="Detektor Hoaks", page_icon="🚫")

# Judul utama di halaman
st.title("🔍 Aplikasi Detektor Hoaks")
st.markdown("---")
st.write("Selamat datang! Masukkan sebuah teks berita di bawah ini untuk memprediksi apakah berita tersebut FAKTA atau HOAX.")

# Jika model tidak ditemukan, tampilkan error
if model is None or vectorizer is None:
    st.error("❌ Gagal memuat model! Pastikan file 'model_hoax.joblib' dan 'vectorizer_hoax.joblib' ada di folder yang sama.")
else:
    # Area teks untuk input pengguna
    user_input = st.text_area("Teks Berita:", "", height=250)

    # Buat tombol untuk "Cek"
    if st.button("Analisis Teks Ini"):
        if len(user_input) < 20:
            st.warning("⚠️ Teks terlalu pendek. Silakan masukkan teks berita yang lebih lengkap untuk dianalisis.")
        else:
            # 1. Tampilkan status "loading"
            with st.spinner('Model sedang menganalisis...'):
                time.sleep(1) # Jeda sedikit agar terlihat

                # 2. Bersihkan teks inputan
                teks_bersih = bersihkan_teks(user_input)

                # 3. Ubah teks jadi angka (vectorize)
                teks_vector = vectorizer.transform([teks_bersih])

                # 4. Lakukan Prediksi
                hasil_prediksi = model.predict(teks_vector)
                probabilitas = model.predict_proba(teks_vector)

                label = hasil_prediksi[0]

                # 5. Tampilkan hasilnya
                if label == 1:
                    keyakinan = probabilitas[0][1] * 100
                    st.error(f"❌ Hasil: HOAX (Keyakinan: {keyakinan:.2f}%)")
                    st.snow() # Efek salju untuk "HOAX"
                else:
                    keyakinan = probabilitas[0][0] * 100
                    st.success(f"✅ Hasil: FAKTA (Bukan Hoax) (Keyakinan: {keyakinan:.2f}%)")
                    st.balloons() # Efek balon untuk "FAKTA"

st.markdown("---")
st.caption("Proyek Akhir AI (NLP) - Dibuat dengan Streamlit & Scikit-learn")