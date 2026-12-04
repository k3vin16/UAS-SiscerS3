
# RempahClassify — Sistem Cerdas Identifikasi & Klasifikasi Rempah Nusantara

## 1. Masalah yang Diselesaikan

Indonesia memiliki kekayaan rempah-rempah Nusantara yang sangat beragam, namun banyak di antaranya memiliki kemiripan bentuk fisik, warna, dan tekstur yang sulit dibedakan secara visual oleh masyarakat awam, pelajar, maupun pelaku usaha kuliner pemula (misalnya antara jahe, lengkuas, kunyit, dan kencur; atau ketumbar, lada, dan jinten).

**RempahClassify** menyelesaikan permasalahan tersebut dengan menyediakan aplikasi web berbasis *Hybrid AI* (gabungan *Computer Vision* dan *Generative AI*) yang mampu mengenali 31 jenis rempah Nusantara secara instan melalui unggahan foto maupun kamera langsung, lengkap dengan informasi nama ilmiah, khasiat herbal, serta rekomendasi penggunaannya dalam masakan Nusantara. Sistem juga dilengkapi kemampuan menyaring objek non-rempah agar tidak memberikan prediksi palsu pada benda asing.

---

## 2. Dataset

- **Sumber:** [Indonesian Spices Dataset — Kaggle](https://www.kaggle.com/datasets/albertnathaniel12/indonesian-spices-dataset), dikurasi dan ditambahkan kelas negatif bukan rempah untuk validasi *out-of-distribution*.
- **Lisensi:** Open Database / Database Contents (Kaggle) — digunakan untuk keperluan akademik dan edukasi.
- **Jumlah data:** 31 kelas (30 jenis rempah Nusantara + 1 kelas negatif bukan rempah), dibagi dengan proporsi 80% data latih (*training*) dan 20% data uji (*testing*).

---

## 3. Metode

Sistem ini menggunakan pendekatan **Hybrid AI** yang menggabungkan dua metode utama:

### 3.1. Convolutional Neural Network (CNN) — Transfer Learning MobileNetV2 (PyTorch)

- Arsitektur **MobileNetV2** digunakan sebagai *feature extractor* karena memanfaatkan *Depthwise Separable Convolutions* dan *Inverted Residuals* yang ringan sehingga proses inferensi di server web berjalan cepat dengan akurasi tinggi.

- Citra input melalui tahapan *preprocessing* (konversi RGB, *resize* ke ukuran 224 × 224 piksel, dan normalisasi standar ImageNet) sebelum masuk ke lapisan *classifier* (`nn.Linear(1280, 31)`) dengan aktivasi **Softmax** untuk menghasilkan distribusi probabilitas Top-3.

- Diterapkan mekanisme **Confidence Thresholding (< 60%)** dan deteksi kelas **`bukan rempah`** untuk menangani gambar buram atau objek non-rempah.

### 3.2. Generative AI — Groq Large Language Model (LLM) API

- Setelah model CNN memprediksi jenis rempah beserta skor keyakinannya, backend Django mengirimkan konteks hasil tersebut ke **Groq API** (`llama-3.1-8b-instant`) untuk menyusun informasi senyawa aktif, rekomendasi 2 masakan/minuman Nusantara, serta tips penyimpanan secara dinamis.

---

## 4. Hasil & Evaluasi

Model dievaluasi menggunakan data uji (20% dari total dataset) dengan metrik klasifikasi multi-kelas (**Accuracy**, **Weighted Precision**, **Weighted Recall**, dan **Weighted F1-Score**) yang tersimpan pada `models/eval_metrics.joblib` dan ditampilkan secara otomatis di antarmuka aplikasi.

### Tabel Uji Kasus (*Black-Box & Functional Testing*)

| No. | Skenario Uji | Metode Input | Output yang Diharapkan | Hasil Sistem | Status |
|:---:|---|---|---|---|:---:|
| 1 | Unggah foto rempah jelas (mis. Bawang Putih / Kunyit) | Upload File (`.jpg` / `.png`) | Terdeteksi kelas yang sesuai dengan *confidence* ≥ 60%, tampil Top-3 & rekomendasi AI Groq | Terdeteksi akurat (*confidence* > 85%), informasi botani & AI insight tampil lengkap | **Berhasil** |
| 2 | Unggah gambar format modern (`.webp` / `.avif`) | Drag & Drop File | Otomatis dikonversi ke `.jpg` di sisi klien dan diprediksi tanpa error | Konversi HTML5 Canvas berjalan mulus dan terklasifikasi akurat | **Berhasil** |
| 3 | Pengujian sampel cepat bawaan | Klik tombol Simulasi Cepat (*Jahe, Kunyit, Lada*) | Mengambil foto acak asli dari dataset dan langsung menampilkan hasil deteksi | Gambar sampel termuat dan terprediksi sesuai labelnya | **Berhasil** |
| 4 | Unggah banyak foto sekaligus | *Batch Upload* (3 foto berbeda) | Seluruh foto diproses berurutan dan ditampilkan dalam tabel rekapitulasi batch | Ketiga foto diproses otomatis dengan ringkasan label & akurasinya | **Berhasil** |
| 5 | Arahkan kamera ke objek non-rempah (mis. tangan/pulpen) | Kamera Langsung (WebRTC) | Sistem mengenali sebagai `bukan rempah` atau menampilkan peringatan keyakinan rendah | Status **Objek Non-Rempah** muncul dan pemanggilan AI kuliner dilewati | **Berhasil** |

---

## 5. Cara Menjalankan

Aplikasi utama dibangun menggunakan **Django** (dan juga tersedia versi prototipe awal berbasis **Streamlit**).

### 5.1. Persiapan Lingkungan & Instalasi Dependensi

```bash
# Clone repositori
git clone https://github.com/k3vin16/UAS-SiscerS3.git
cd UAS-SiscerS3

# Instal seluruh library yang dibutuhkan
pip install -r requirements.txt

# Salin file konfigurasi environment dan masukkan Groq API Key Anda
cp .env.example .env
```

### 5.2. Menjalankan Aplikasi Web Utama (Django)

```bash
python manage.py runserver
```

Buka browser dan akses **http://127.0.0.1:8000/** (atau akses versi deployment online pada domain Vercel proyek ini).

### 5.3. Deploy dengan Docker ke Hostless

Repositori ini menyertakan `Dockerfile`. Hubungkan repositori GitHub di Hostless sebagai **App**, pilih build dari Dockerfile, lalu atur port layanan ke `8000`. Container menjalankan migrasi Django saat startup dan melayani aplikasi dengan Gunicorn.

Atur environment variables berikut pada layanan Hostless:

- `DJANGO_SECRET_KEY`: secret key acak untuk deployment.
- `ALLOWED_HOSTS`: hostname Hostless yang diberikan untuk aplikasi, tanpa `https://`.
- `CSRF_TRUSTED_ORIGINS`: origin aplikasi, misalnya `https://domain-aplikasi`.
- `GROQ_API_KEY`: API key Groq bila fitur insight AI ingin digunakan.
- `PORT`: port aplikasi jika Hostless tidak mengaturnya otomatis (default `8000`).

SQLite di container diarahkan ke `/tmp/db.sqlite3` dan bersifat sementara. Jika Hostless menyediakan persistent volume untuk aplikasi, arahkan `DATABASE_PATH` ke file SQLite pada volume tersebut agar database bertahan setelah container diganti.

### 5.4. Menjalankan Versi Prototipe Streamlit (Opsional)

```bash
streamlit run app.py
```

---

## 6. Refleksi Singkat

### Apa yang Berhasil

Integrasi *Transfer Learning* **MobileNetV2** ke dalam arsitektur web *full-stack* Django berjalan sangat responsif dengan waktu inferensi di bawah 1 detik per gambar. Penggabungan dengan **Groq LLM API**, konversi format citra otomatis via HTML5 Canvas, dukungan kamera langsung (WebRTC), serta penambahan kelas negatif `bukan rempah` membuat aplikasi layak digunakan secara nyata.

### Apa Keterbatasannya

Akurasi prediksi masih sensitif terhadap pencahayaan yang terlalu gelap, latar belakang yang terlalu ramai, atau kondisi rempah yang sudah dihaluskan menjadi bubuk (karena dataset mayoritas berisi rempah utuh/irisan segar). Selain itu, ukuran pustaka PyTorch cukup besar saat di-*deploy* ke lingkungan *serverless*.

### Apa Rencana Perbaikan

Menambahkan variasi dataset rempah dalam bentuk bubuk dan kondisi pencahayaan minim (*data augmentation* lebih agresif), mengonversi bobot model `.pth` ke format **ONNX Runtime** agar ukuran *deployment* jauh lebih ringan dan cepat di lingkungan cloud/serverless, serta menambahkan fitur riwayat deteksi berbasis akun pengguna.
