import os
import glob
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Galeri Dataset | RempahClassify", page_icon="🖼️", layout="wide")

st.title("🖼️ Galeri & Distribusi Dataset Rempah")
st.markdown("Melihat jumlah gambar dan contoh foto asli pada masing-masing folder kelas rempah.")
st.markdown("---")

dataset_dir = "dataset_rempah"
if not os.path.exists(dataset_dir):
    st.error("Folder `dataset_rempah` tidak ditemukan.")
    st.stop()

classes = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
counts = []
for cls in classes:
    files = glob.glob(os.path.join(dataset_dir, cls, "*.*"))
    counts.append({"Jenis Rempah": cls, "Jumlah Foto": len(files)})

df_counts = pd.DataFrame(counts)
st.metric("Total Kelas Rempah Terlatih", f"{len(classes)} Kelas", f"Total {df_counts['Jumlah Foto'].sum()} Foto")

fig = px.bar(
    df_counts,
    x="Jenis Rempah",
    y="Jumlah Foto",
    color="Jenis Rempah",
    text="Jumlah Foto",
    title="Jumlah Gambar per Kelas Rempah",
    template="plotly_white"
)
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
selected_cls = st.selectbox("Pilih Kelas Rempah untuk Melihat Contoh Foto Asli:", options=classes)
sample_files = glob.glob(os.path.join(dataset_dir, selected_cls, "*.*"))[:6]

cols = st.columns(3)
for idx, img_path in enumerate(sample_files):
    with cols[idx % 3]:
        st.image(img_path, caption=os.path.basename(img_path), use_container_width=True)