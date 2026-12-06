import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Persetujuan Pinjaman", page_icon="🏦", layout="centered")


@st.cache_resource
def muat_model():
    return joblib.load("model_loan_terbaik.pkl")


paket = muat_model()
model = paket["model"]
scaler = paket["scaler"]
kolom = paket["kolom"]
batas = paket["threshold"]

st.title("🏦 Prediksi Persetujuan Pinjaman")
st.caption("Kelompok 4 · Model: Random Forest (hasil tuning) · Dataset: Loan Approval Prediction (Kaggle)")
st.write("Isi data pemohon di bawah, lalu klik **Prediksi**.")

col1, col2 = st.columns(2)
with col1:
    no_of_dependents = st.number_input("Jumlah tanggungan", min_value=0, max_value=10, value=2, step=1)
    pendidikan = st.selectbox("Pendidikan", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Wiraswasta (self employed)", ["No", "Yes"])
    income_annum = st.number_input("Pendapatan per tahun", min_value=0, value=6_000_000, step=100_000)
    loan_amount = st.number_input("Jumlah pinjaman", min_value=0, value=15_000_000, step=100_000)
    loan_term = st.number_input("Jangka waktu pinjaman (tahun)", min_value=1, max_value=30, value=12, step=1)
with col2:
    cibil_score = st.slider("CIBIL score", min_value=300, max_value=900, value=750)
    residential = st.number_input("Nilai aset residensial", min_value=0, value=5_000_000, step=100_000)
    commercial = st.number_input("Nilai aset komersial", min_value=0, value=3_000_000, step=100_000)
    luxury = st.number_input("Nilai aset mewah", min_value=0, value=10_000_000, step=100_000)
    bank_asset = st.number_input("Nilai aset di bank", min_value=0, value=4_000_000, step=100_000)

if st.button("Prediksi", type="primary"):
    # Pengkodean harus sama dengan di notebook (Bab 3)
    data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": 1 if pendidikan == "Graduate" else 0,
        "self_employed": 1 if self_employed == "Yes" else 0,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential,
        "commercial_assets_value": commercial,
        "luxury_assets_value": luxury,
        "bank_asset_value": bank_asset,
    }])[kolom]

    prob = model.predict_proba(scaler.transform(data))[0, 1]

    st.divider()
    if prob >= batas:
        st.success("✅ Prediksi: **APPROVED** (pinjaman disetujui)")
    else:
        st.error("❌ Prediksi: **REJECTED** (pinjaman ditolak)")
    st.metric("Probabilitas Approved", f"{prob:.2%}")
    st.progress(float(prob))
    if 0.4 <= prob <= 0.6:
        st.warning("Probabilitas mendekati 50%, sebaiknya ditinjau manual oleh petugas.")

with st.expander("Tentang model"):
    st.write(
        "Model dilatih pada 80% data dan diuji pada 20% data. "
        "Hasil pada data uji: accuracy 98,95%, F1-Score 0,9916, ROC-AUC 0,9986. "
        "Aplikasi ini hanya **alat bantu keputusan**, bukan pengganti petugas bank."
    )
