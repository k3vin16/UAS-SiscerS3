
# Spesifikasi Kebutuhan & Arsitektur Sistem — RempahClassify

Dokumen ini menjelaskan kebutuhan fungsional, non-fungsional, arsitektur *Hybrid AI* (*Computer Vision* + *Generative AI*), serta alur pemrosesan citra pada aplikasi web **RempahClassify**.

---

# 1. Gambaran Umum & Kebutuhan Sistem

## 1.1. Kebutuhan Fungsional

Sistem RempahClassify memiliki beberapa kebutuhan fungsional sebagai berikut:

- **Klasifikasi Citra Rempah:** Sistem mampu mengklasifikasikan citra ke dalam **31 kelas** (30 jenis rempah Nusantara + 1 kelas negatif `bukan rempah`).

- **Multi-Metode Input:** Mendukung unggah foto tunggal, unggah banyak foto sekaligus (*batch upload*), simulasi cepat dari sampel dataset, serta tangkapan kamera langsung (*real-time WebRTC capture*).

- **Client-Side Image Standardization:** Mengonversi format gambar modern (`.webp`, `.avif`, `.jxl`, `.png`) menjadi standar `.jpg` via HTML5 Canvas sebelum dikirim ke backend.

- **Confidence Thresholding & Out-of-Distribution Filtering:** Memberikan peringatan visual apabila skor keyakinan (*confidence*) `< 60%` dan menolak objek non-rempah apabila kelas tertinggi adalah `bukan rempah`.

- **Generative AI Culinary & Herbal Enrichment:** Menghasilkan informasi senyawa aktif, rekomendasi masakan Nusantara, dan tips penyimpanan secara dinamis menggunakan **Groq LLM API**.

## 1.2. Kebutuhan Non-Fungsional & Tech Stack

| Komponen | Teknologi / Spesifikasi |
|---|---|
| **Backend Framework** | Python 3.11+ & Django 5/6 (Arsitektur Monolithic Web + REST JSON Endpoint) |
| **Deep Learning Engine** | PyTorch & Torchvision (`MobileNetV2`) |
| **Generative AI SDK** | Groq Python SDK (`llama-3.1-8b-instant` dengan *auto-fallback* model aktif) |
| **Frontend UI/UX** | HTML5, CSS3, Bootstrap 5.3, Vanilla JavaScript, HTML5 Canvas, WebRTC API (mendukung *Light/Dark Mode*) |
| **Deployment & Hosting** | GitHub (Version Control) & Vercel Serverless Python Runtime |

---

# 2. Diagram Arsitektur Sistem (Hybrid AI)

Diagram berikut menggambarkan arsitektur *Client–Server* yang menggabungkan model *Convolutional Neural Network* (CNN) lokal dengan *Large Language Model* (LLM) berbasis cloud.

```mermaid
flowchart TB
    subgraph Client["Frontend (Browser - Bootstrap 5 & Vanilla JS)"]
        UI["Antarmuka Web (Light/Dark Mode)"]
        Input1["Unggah File / Batch Drag & Drop"]
        Input2["Kamera Langsung (WebRTC)"]
        Input3["Simulasi Cepat (Jahe, Kunyit, Lada)"]
        Canvas["HTML5 Canvas (Konversi ke JPEG 0.92)"]

        Input1 --> Canvas
        Input2 --> Canvas
        UI --- Input1
        UI --- Input2
        UI --- Input3
    end

    subgraph Server["Backend (Django Web Framework)"]
        Router["URL Router (urls.py)"]
        ViewIndex["View Halaman Utama (/)"]
        ViewSample["View Sampel Dataset (/sample/)"]
        ViewPredict["API Inferensi (/predict/)"]
        Preproc["Preprocessing (Resize 224x224 + Normalisasi ImageNet)"]
        Postproc["Post-Processing (Softmax, Top-3 & Threshold 60%)"]

        Router --> ViewIndex
        Router --> ViewSample
        Router --> ViewPredict
        ViewPredict --> Preproc
        Postproc --> ViewPredict
    end

    subgraph AI_Engine["Hybrid AI Engine"]
        CNN["PyTorch MobileNetV2 (mobilenet_spices.pth - 31 Kelas)"]
        Metrics["Artefak Evaluasi (eval_metrics.joblib)"]
        Groq["Groq LLM API (Analisis Senyawa & Kuliner)"]

        Preproc --> CNN
        CNN --> Postproc
        Postproc -- "Jika Rempah Valid" --> Groq
        Groq --> Postproc
        Metrics --> ViewIndex
    end

    Canvas -- "HTTP POST (FormData / JSON)" --> Router
    Input3 -- "HTTP GET" --> Router
    ViewPredict -- "JSON Response (Prediksi + AI Insight)" --> UI
```

---

# 3. Alur Pipeline Inferensi & Pengambilan Keputusan

Berikut adalah urutan logika pemrosesan setiap kali gambar dikirimkan oleh pengguna.

```mermaid
sequenceDiagram
    autonumber
    actor User as Pengguna
    participant FE as Frontend (JS + Canvas)
    participant DJ as Django Backend (views.py)
    participant CNN as MobileNetV2 (PyTorch)
    participant LLM as Groq LLM API

    User->>FE: Pilih foto / Jepret kamera / Klik sampel
    FE->>FE: Render ke HTML5 Canvas & konversi ke JPEG
    FE->>DJ: POST /predict/ (kirim file citra)
    DJ->>DJ: Validasi citra RGB, Resize 224x224, Tensor Normalization
    DJ->>CNN: Forward pass (torch.no_grad)
    CNN-->>DJ: Logits 31 kelas -> Softmax Probabilities (Top-3)

    alt Kelas Teratas == "bukan rempah"
        DJ-->>FE: Status: Objek Non-Rempah (Lewati LLM)
    else Rempah Terdeteksi
        DJ->>LLM: Prompt (Nama Rempah + Confidence Score)
        LLM-->>DJ: Insight (Senyawa Aktif, 2 Masakan, Tips Simpan)
        DJ-->>FE: JSON (Label, Confidence, Top-3, Info Botani, AI Insight)
    end

    FE->>User: Tampilkan hasil, sorot chip kelas, & catat ke Riwayat Sesi
```

---

# 4. Arsitektur Model Deep Learning (MobileNetV2)

Sistem menggunakan pendekatan **Transfer Learning** pada arsitektur **MobileNetV2** dengan rincian lapisan sebagai berikut:

| Tahap / Layer | Dimensi Input → Output | Keterangan Teknis |
|---|---|---|
| **Input Layer** | `3 × 224 × 224` | Citra RGB yang telah dinormalisasi (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). |
| **Feature Extractor** | `3 × 224 × 224 → 1280 × 7 × 7` | 17 blok *Inverted Residual* dengan *Depthwise Separable Convolutions* untuk efisiensi komputasi tinggi. |
| **Global Average Pooling** | `1280 × 7 × 7 → 1280` | Mereduksi dimensi spasial menjadi vektor fitur 1 dimensi berukuran 1280. |
| **Custom Classifier Head** | `1280 → 31` | Lapisan *Dropout* + `nn.Linear(1280, 31)` yang disesuaikan dengan 30 kelas rempah + 1 kelas `bukan rempah`. |
| **Output Activation** | `31 → [0, 1]³¹` | Fungsi **Softmax** untuk menghasilkan distribusi probabilitas tiap kelas. |

---

# 5. Struktur Direktori Proyek

Berikut merupakan struktur direktori proyek **RempahClassify** beserta fungsi dari masing-masing file dan folder.

```text
RempahClassify/
│
├── classifier/                  # Aplikasi inti klasifikasi & antarmuka web
│   ├── templates/classifier/
│   │   └── index.html           # Frontend responsif (Bootstrap 5, Canvas, WebRTC, Dark Mode)
│   ├── urls.py                  # Routing endpoint (/, /predict/, /sample/<spice_name>/)
│   └── views.py                 # Logika inferensi PyTorch MobileNetV2 & integrasi Groq API
│
├── models/                      # Artefak model terlatih
│   ├── mobilenet_spices.pth     # Bobot model MobileNetV2 (31 kelas)
│   ├── eval_metrics.joblib      # Metrik hasil evaluasi (Accuracy, Precision, Recall, F1)
│   └── spice_scaler.joblib      # Scaler pendukung eksperimen pemodelan
│
├── rempah_web/                  # Konfigurasi utama proyek Django
│   ├── settings.py              # Konfigurasi aplikasi, static files, & keamanan host
│   ├── urls.py                  # Root URL dispatcher
│   └── wsgi.py                  # Entry point server WSGI untuk Vercel
│
├── images/                      # Aset visual (LOGO REMPAH.jpg)
│
├── pages/ & app.py              # Versi prototipe awal berbasis Streamlit
│
├── train_model.py               # Skrip pelatihan Transfer Learning MobileNetV2
├── requirements.txt             # Daftar dependensi Python (PyTorch CPU-optimized)
├── vercel.json                  # Konfigurasi deployment Vercel
└── .env.example                 # Template environment variable (GROQ_API_KEY)
```

---

**RempahClassify — Sistem Cerdas Identifikasi & Klasifikasi Rempah Nusantara**
