import os
from datetime import datetime
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Deteksi Rempah | RempahClassify", page_icon="📷", layout="wide")

if "spice_history" not in st.session_state:
    st.session_state.spice_history = []

INFO_REMPAH = {
    "jahe": "Rimpang beraroma hangat dan pedas; digunakan untuk minuman herbal (wedang jahe), tumisan, dan penghilang bau amis.",
    "kunyit": "Rimpang berwarna kuning-oranye pekat (mengandung kurkumin); pewarna alami masakan kuning, jamu, dan bumbu opor/gulai.",
    "lengkuas": "Rimpang berserat keras dengan aroma segar; bumbu wajib rendang, sayur asem, soto, dan ayam goreng lengkuas.",
    "kencur": "Rimpang kecil beraroma khas tajam; bahan utama seblak, pecel, urap, dan jamu beras kencur.",
    "bawang merah": "Umbi lapis berwarna merah keunguan; bumbu dasar hampir semua masakan Nusantara dan bawang goreng.",
    "bawang putih": "Umbi berwarna putih beraroma kuat; bumbu dasar tumisan, sup, dan penambah cita rasa gurih.",
    "bawang bombai": "Umbi berukuran besar dengan rasa manis lembut; cocok untuk tumisan, saus, dan masakan panggang.",
    "kemiri": "Biji berwarna putih kekuningan kaya minyak; pengental dan penambah rasa gurih pada bumbu halus.",
    "serai": "Batang beraroma sitrus segar; digunakan pada soto, pepes, rendang, dan minuman hangat.",
    "cengkeh": "Kuncup bunga kering beraroma kuat; bumbu semur, gulai, kue, serta bahan minuman tradisional.",
    "kayu manis": "Kulit batang kering beraroma manis hangat; campuran gulai, kari, kolak, dan kue.",
    "bunga lawang": "Rempah berbentuk bintang delapan; memberikan aroma khas pada semur, kari, dan sup daging.",
    "kapulaga": "Polong biji beraroma harum segar; bumbu masakan bersantan seperti gulai dan kari.",
    "pala": "Biji aromatik hangat; bumbu penyedap sup, semur, dan olahan daging.",
    "lada": "Biji pedas hangat; penyedap universal untuk berbagai hidangan berkuah maupun tumisan.",
    "biji ketumbar": "Biji bulat kecil beraroma harum ringan; bumbu utama tempe goreng, bacem, dan opor.",
    "jinten": "Biji kecil lonjong beraroma tajam; pelengkap bumbu kari, gulai, dan opor.",
    "adas": "Biji aromatik mirip jinten dengan rasa manis ringan; digunakan pada gulai dan jamu tradisional.",
    "asam jawa": "Daging buah berwarna cokelat kehitaman dengan rasa asam segar; bumbu sayur asem dan minuman.",
    "kluwek": "Biji fermentasi berwarna hitam pekat; bahan utama rawon dan brongkos.",
    "saffron": "Putik bunga kering berwarna merah keemasan; pewarna dan pemberi aroma mewah pada nasi kebuli/briyani.",
    "vanili": "Polong hitam harum; penambah aroma pada kue, roti, dan minuman manis.",
    "wijen": "Biji kecil pipih gurih; taburan onde-onde, kue, dan minyak wijen.",
    "andaliman": "Rempah khas Batak dengan sensasi kelu/getir di lidah; bumbu utama arsik dan sambal tuktuk.",
    "daun salam": "Daun aromatik; pengharum alami masakan berkuah, tumisan, dan nasi uduk.",
    "daun jeruk": "Daun beraroma sitrus tajam; penyegar aroma soto, rendang, dan sambal.",
    "daun kemangi": "Daun wangi segar; lalapan, pepes ikan, dan sayur bening.",
    "daun ketumbar": "Daun segar beraroma khas; taburan sup, tom yum, dan hidangan Asia.",
    "kayu secang": "Serutan kayu yang menghasilkan warna merah cerah saat diseduh; bahan utama wedang uwuh.",
    "bukan rempah": "Objek yang terdeteksi pada kamera bukan termasuk kategori rempah-rempah dapur."
}

@st.cache_resource
def load_cnn_model():
    model_path = "models/mobilenet_spices.pth"
    if not os.path.exists(model_path):
        return None, None
    checkpoint = torch.load(model_path, map_location=torch.device("cpu"))
    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names

transform_infer = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.title("📷 Deteksi Jenis Rempah via Kamera / Foto")
st.markdown("Ambil foto rempah langsung menggunakan **Kamera** atau **Unggah Gambar** dari perangkat Anda.")
st.markdown("---")

model, class_names = load_cnn_model()
if model is None:
    st.error("Model MobileNetV2 belum ditemukan! Jalankan perintah `python train_model.py` terlebih dahulu.")
    st.stop()

source_option = st.radio(
    "Pilih Metode Pengambilan Gambar:",
    options=["📸 Ambil Foto Langsung dari Kamera", "📁 Unggah File Foto (JPG/PNG)"],
    horizontal=True
)

img_file = None
if source_option == "📸 Ambil Foto Langsung dari Kamera":
    img_file = st.camera_input("Arahkan rempah ke tengah kamera lalu klik tombol foto")
else:
    img_file = st.file_uploader("Pilih foto rempah dari komputer/HP Anda", type=["jpg", "jpeg", "png", "webp"])

if img_file is not None:
    pil_img = Image.open(img_file).convert("RGB")
    input_tensor = transform_infer(pil_img).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()

    best_idx = int(np.argmax(probs))
    prediction = class_names[best_idx]
    max_conf = float(probs[best_idx] * 100)

    st.markdown("---")
    col_img, col_res = st.columns([1, 1.5])

    with col_img:
        st.image(pil_img, caption="Gambar yang Dianalisis", use_container_width=True)

    with col_res:
        st.subheader("Hasil Identifikasi Rempah")

        # Cek ambang batas keyakinan (minimal 45%) atau kelas 'bukan rempah'
        if max_conf < 45.0 or prediction.lower() == "bukan rempah":
            st.warning(f"### ⚠️ Objek Tidak Dikenali sebagai Rempah (Keyakinan: {max_conf:.2f}%)")
            st.info("Pastikan objek rempah berada jelas di tengah kamera dan bukan latar belakang/wajah.")
            status_label = "TIDAK DIKENALI / BUKAN REMPAH"
        else:
            st.success(f"### Terdeteksi: **{prediction.upper()}**")
            keterangan = INFO_REMPAH.get(prediction.lower(), "Rempah-rempah khas kuliner Nusantara.")
            st.info(f"**Kegunaan & Ciri Khas:** {keterangan}")
            status_label = prediction.upper()

        st.metric("Tingkat Keyakinan Model", f"{max_conf:.2f}%")

        prob_df = pd.DataFrame({
            "Jenis Rempah": class_names,
            "Peluang (%)": probs * 100
        }).sort_values(by="Peluang (%)", ascending=False).head(5).sort_values(by="Peluang (%)", ascending=True)

        fig = px.bar(
            prob_df,
            x="Peluang (%)",
            y="Jenis Rempah",
            orientation="h",
            text=prob_df["Peluang (%)"].apply(lambda x: f"{x:.1f}%"),
            title="5 Prediksi Teratas (Top-5 Probabilitas)",
            color="Peluang (%)",
            color_continuous_scale="Greens",
            template="plotly_white"
        )
        fig.update_layout(xaxis_range=[0, 105], coloraxis_showscale=False, height=300)
        st.plotly_chart(fig, use_container_width=True)

        st.session_state.spice_history.insert(0, {
            "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Metode": "Kamera" if "Kamera" in source_option else "Unggah Foto",
            "Hasil Deteksi": status_label,
            "Keyakinan (%)": round(max_conf, 2)
        })