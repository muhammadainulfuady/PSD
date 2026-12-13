# Project Team

Assalamualaikum Wr. Wb.

Halaman ini memuat dokumentasi ringkas proyek kelompok kami (**Kelompok 4 — Proyek Sains Data IF 5B**) yang berfokus pada pengembangan sistem kecerdasan buatan berbasis **pemrosesan sinyal audio** dan **visi komputer** menggunakan metodologi **CRISP-DM**.

---

## 👥 Anggota Tim

| Nama Lengkap         | NIM          |
| :------------------- | :----------- |
| Muhammad Ainul Fuady | 240411100009 |
| Irwan Dwi Mukhlisin  | 240411100010 |
| A. Fikri Mutawwakil  | 240411100105 |

---

## 1. Klasifikasi Audio — Voice Authenticity Detector (Human vs. AI)

Proyek ini mengembangkan sistem deteksi keaslian suara untuk membedakan **suara manusia asli (`Human Voice`)** dan **suara hasil sintesis kecerdasan buatan (`AI Generated Voice`)** guna mengantisipasi penyalahgunaan *deepfake audio*.

### Deskripsi Dasar Proyek
- **Metodologi:** 6 fase **CRISP-DM** (*Business Understanding* hingga *Deployment*).
- **Dataset:** 301 file audio `.wav` terstandarisasi (16-bit PCM, 16.000 Hz Mono) yang terdiri dari **150 rekaman suara manusia asli** dan **151 rekaman suara AI**, disegmentasi per 5 detik menjadi **1.582 segmen**.
- **Ekstraksi & Seleksi Fitur:** Mengekstrak **48 fitur akustik** (*time-domain*, *spectral*, *pitch F0*, dan *MFCC*), lalu diseleksi menjadi **20 fitur terbaik** menggunakan *Random Forest Gini Importance*.
- **Model & Evaluasi:** Menggunakan arsitektur Deep Learning **1D-CNN (`AudioCNN1D`)** berbasis PyTorch dengan skema *leakage-free group split*. Pada 345 segmen uji, model mencapai **Akurasi 98,55%**, **F1-Score 98,59%**, **Presisi 99,43%**, dan **Recall 97,77%**.
- **Deployment:** Aplikasi web berbasis **Flask** dan kontainer **Docker Compose** (port `2006`) untuk pengujian unggah file audio (`.wav`/`.mp3`).

### Tautan Proyek
- 🌐 **Web Statis (Dokumentasi Jupyter Book):** [https://muhammadainulfuady.github.io/AudioClasification/voices.html](https://muhammadainulfuady.github.io/AudioClasification/voices.html)
- 💻 **Repository GitHub:** [https://github.com/muhammadainulfuady/AudioClasification](https://github.com/muhammadainulfuady/AudioClasification)

---

## 2. Klasifikasi Citra Kerapian Sandal (Rapi vs. Berantakan)

Proyek ini mengembangkan sistem visi komputer untuk mendeteksi kondisi kerapian alas kaki/sandal (**Rapi** vs. **Berantakan**) menggunakan dataset citra asli yang diambil secara langsung di area Fakultas Teknik, tepatnya di **Lantai 2 Gedung Eksakta** (Laboratorium Sistem Terdistribusi dan Laboratorium Riset Kecerdasan Komputasional).

### Deskripsi Dasar Proyek
- **Metodologi:** 6 fase **CRISP-DM**.
- **Dataset:** **403 citra asli** yang dibagi secara berstrata menjadi **80% data latih (322 citra)** dan **20% data uji (81 citra)**.
- **Ekstraksi Fitur (18 Fitur Terstandarisasi):**
  1. **Warna RGB (6 fitur):** rata-rata dan standar deviasi kanal Merah, Hijau, Biru.
  2. **Tepi & Orientasi Sudut (5 fitur):** *Laplacian variance*, *edge density*, serta entropi dan dominansi orientasi gradien.
  3. **Tekstur Multi-Arah GLCM (4 fitur):** *contrast*, *homogeneity*, *energy*, dan *correlation*.
  4. **Cakupan & Sebaran Spasial Objek (3 fitur):** proporsi area objek dan sebaran spasial X/Y, dilengkapi aturan domain detektor lantai kosong (`< 2,0%` rasio objek otomatis diklasifikasikan **Rapi**).
- **Model:** Pipeline `StandardScaler` dan **Ensemble Learning (`Soft Voting`)** (`model_sandal_ensemble.pkl`).
- **Deployment:** Aplikasi web berbasis **Flask** dan kontainer **Docker Compose** (port `8032`) yang mendukung pengujian melalui **Kamera Browser** (dengan kunci otomatis 5 detik saat stabil), **Kamera ESP32-CAM (`ShoeSense-CAM`)**, **Kamera Server Lokal**, serta **Unggah Foto**.

### Tautan Proyek
- 🌐 **Web Statis (Dokumentasi Jupyter Book):** [https://muhammadainulfuady.github.io/ProjectImageClasification/code/main.html](https://muhammadainulfuady.github.io/ProjectImageClasification/code/main.html)
- 💻 **Repository GitHub:** [https://github.com/muhammadainulfuady/ProjectImageClasification](https://github.com/muhammadainulfuady/ProjectImageClasification)

---

```{tip}
Silakan klik tautan **Web Statis** di atas untuk melihat rincian kode, grafik eksplorasi, dan hasil evaluasi lengkap dari masing-masing proyek tim.
```
