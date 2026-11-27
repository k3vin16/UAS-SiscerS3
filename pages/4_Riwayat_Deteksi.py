import pandas as pd
import streamlit as st

st.set_page_config(page_title="Riwayat Deteksi | RempahClassify", page_icon="🕒", layout="wide")

if "spice_history" not in st.session_state:
    st.session_state.spice_history = []

st.title("🕒 Riwayat Hasil Deteksi Rempah")
st.markdown("---")

if len(st.session_state.spice_history) == 0:
    st.info("Belum ada riwayat deteksi. Silakan foto atau unggah gambar rempah pada halaman **Deteksi Rempah**.")
    if st.button("Ke Halaman Deteksi Rempah", type="primary"):
        st.switch_page("pages/1_Deteksi_Rempah.py")
else:
    df_hist = pd.DataFrame(st.session_state.spice_history)
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Total Deteksi Sesi Ini", len(df_hist))
    c2.metric("Rempah Terbanyak", df_hist["Hasil Deteksi"].mode()[0])
    with c3:
        if st.button("🗑️ Hapus Riwayat", use_container_width=True):
            st.session_state.spice_history = []
            st.rerun()

    st.dataframe(df_hist, use_container_width=True, hide_index=True)