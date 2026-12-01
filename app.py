"""Aplikasi prediksi kategori ISPU besok dengan Data Quality Gate.

Jalankan lokal:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

from src.dq_rules import POL, validate_input
from src.features import build_inference_row

WARNA = {"BAIK": "#2e7d32", "SEDANG": "#1565c0", "TIDAK SEHAT+": "#c62828"}
SARAN = {
    "BAIK": "Kualitas udara diperkirakan baik. Aktivitas luar ruang aman.",
    "SEDANG": "Kualitas udara diperkirakan sedang. Kelompok sensitif sebaiknya mengurangi aktivitas berat di luar ruang.",
    "TIDAK SEHAT+": "Kualitas udara diperkirakan tidak sehat. Kurangi aktivitas luar ruang dan gunakan masker.",
}

st.set_page_config(page_title="Prediksi ISPU + DQ Gate", page_icon="🌫️", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load("models/model_ispu_lr.joblib")


@st.cache_data
def load_sample():
    return pd.read_csv("data/sample_input.csv")


bundle = load_bundle()
model, meta = bundle["model"], bundle["meta"]

# ---------- Sidebar: model card ----------
with st.sidebar:
    st.header("Model card")
    st.write(f"**Versi:** {meta['version']}")
    st.write(f"**Dilatih:** {meta['trained_on']}")
    st.write(f"**Rentang data:** {meta['data_range']}")
    st.write(f"**Jumlah baris:** {meta['n_rows']:,}")
    st.write(f"**Macro F1 (test 2024-2025):** {meta['test_metrics']['macro_f1']}")
    st.write(f"**Recall TIDAK SEHAT+:** {meta['test_metrics']['recall_tidak_sehat']}")
    st.caption("Model: Logistic Regression. Sumber data: Satu Data Jakarta (ISPU DKI1-DKI5). "
               "Kategori mengacu pada Permen LHK No. 14 Tahun 2020.")

# ---------- Header ----------
st.title("🌫️ Prediksi Kategori ISPU Besok")
st.write("Masukkan data polutan **7 hari terakhir** dari satu stasiun pemantau (SPKU). "
         "Data akan diperiksa oleh **Data Quality Gate** terlebih dahulu. "
         "Prediksi hanya dijalankan jika data lolos pemeriksaan.")

# ---------- Input ----------
st.subheader("1. Input data")
c1, c2 = st.columns([2, 1])
with c1:
    uploaded = st.file_uploader("Upload CSV (kolom: tanggal, stasiun, pm25, pm10, so2, co, o3, no2)", type="csv")
with c2:
    st.download_button("Unduh template CSV", load_sample().to_csv(index=False),
                       file_name="template_input_ispu.csv", mime="text/csv")

raw = pd.read_csv(uploaded) if uploaded else load_sample()
st.caption("Tabel bisa diedit langsung. Coba ubah nilai menjadi negatif atau hapus satu angka untuk melihat DQ Gate bekerja.")
edited = st.data_editor(raw, num_rows="dynamic", width="stretch", key="editor")

# ---------- DQ Gate ----------
st.subheader("2. Data Quality Gate")
data, errors, warnings = validate_input(edited, bundle["outlier_upper"])

if errors:
    st.error(f"Input DITOLAK. {len(errors)} aturan gagal, prediksi tidak dijalankan.")
    for e in errors:
        st.write(f"❌ {e}")
    st.stop()

st.success("Input LOLOS semua aturan wajib (G01-G08).")
for w in warnings:
    st.warning(w)

# ---------- Prediksi ----------
st.subheader("3. Prediksi")
row = build_inference_row(data)
X = row[bundle["num"] + bundle["cat"]]
pred = model.predict(X)[0]
proba = pd.Series(model.predict_proba(X)[0], index=model.classes_).reindex(list(WARNA))
besok = (data["tanggal"].max() + pd.Timedelta(days=1)).strftime("%d %B %Y")

k1, k2 = st.columns([1, 2])
with k1:
    st.markdown(f"**Stasiun:** {data['stasiun'].iloc[0]}  \n**Prediksi untuk:** {besok}")
    st.markdown(f"<h2 style='color:{WARNA[pred]};margin:0'>{pred}</h2>", unsafe_allow_html=True)
    st.write(SARAN[pred])
with k2:
    st.write("Peluang tiap kategori")
    st.bar_chart(proba.rename("peluang"), horizontal=True)

st.subheader("Riwayat ISPU 7 hari (dihitung ulang dari nilai polutan)")
st.line_chart(data.set_index("tanggal")[["max"] + POL])
with st.expander("Lihat data setelah DQ Gate"):
    st.dataframe(data, width="stretch")
