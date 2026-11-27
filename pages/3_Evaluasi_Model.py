import os
import joblib
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Evaluasi Model | RempahClassify", page_icon="📈", layout="wide")

st.title("📈 Evaluasi & Perbandingan Performa Model")
st.markdown("Hasil pengujian 3 algoritma Machine Learning pada 20% data uji.")
st.markdown("---")

eval_path = "models/eval_metrics.joblib"
if not os.path.exists(eval_path):
    st.error("Data evaluasi belum tersedia. Jalankan `python train_model.py` terlebih dahulu.")
    st.stop()

eval_data = joblib.load(eval_path)
summary_df = eval_data["summary_df"]
cm_dict = eval_data["cm_dict"]
labels = eval_data["labels"]

st.subheader("1. Tabel Komparasi Akurasi 3 Algoritma")
st.dataframe(
    summary_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}"
    }).highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score"], color="#d1fae5"),
    use_container_width=True,
    hide_index=True
)

best_name = summary_df.iloc[0]["Algoritma"]
best_acc = summary_df.iloc[0]["Accuracy"] * 100
st.success(f"**Model Terbaik Terpilih:** **{best_name}** dengan akurasi uji **{best_acc:.2f}%**.")

st.markdown("---")
st.subheader("2. Confusion Matrix Interaktif")
selected_algo = st.selectbox("Pilih Algoritma:", options=summary_df["Algoritma"].tolist())

fig_cm = px.imshow(
    cm_dict[selected_algo],
    x=labels,
    y=labels,
    text_auto=True,
    color_continuous_scale="Greens",
    labels=dict(x="Tebakan Model (Prediksi)", y="Kelas Sebenarnya (Aktual)", color="Jumlah"),
    title=f"Confusion Matrix — {selected_algo}"
)
fig_cm.update_layout(height=600)
st.plotly_chart(fig_cm, use_container_width=True)