# Proyek Sains Data (PSD) — Dashboard Klasifikasi Tutupan Lahan (LULC) Jawa Timur

Repositori ini berisi dokumentasi **Proyek Sains Data IF 5B** serta aplikasi web interaktif **Dashboard Klasifikasi Spasial Tutupan Lahan (LULC) Provinsi Jawa Timur** berbasis **Streamlit** dan **Folium** (terletak di `uts/deploy/app.py`).

## 🚀 Menjalankan Aplikasi via Docker (Server Lab / Lokal)

Aplikasi telah dikonfigurasi agar dapat dijalankan hanya dengan **1 perintah Docker Compose** pada port **`8059`**:

1. **Kloning repositori:**
   ```bash
   git clone https://github.com/muhammadainulfuady/PSD.git
   cd PSD
   ```

2. **Build dan jalankan kontainer:**
   ```bash
   docker compose up --build -d
   ```
   *(Atau jalankan `docker compose up --build` tanpa `-d` untuk memantau log secara langsung.)*

3. **Akses aplikasi web:**
   - **Lokal:** `http://localhost:8059`
   - **Server Lab (Proxmox):** `http://<IP_SERVER_LAB>:8059`

4. **Menghentikan kontainer:**
   ```bash
   docker compose down
   ```

> **Catatan Build Ringan:** Melalui `.dockerignore` dan `Dockerfile`, proses build Docker hanya menyalin aset runtime aplikasi web di `uts/deploy/` (~2,35 MB) serta menginstal pustaka runtime Streamlit (`uts/deploy/requirements.txt`), tanpa menyertakan file raster `.tif` besar maupun pustaka build Jupyter Book.

---

## 💻 Menjalankan Secara Lokal (Tanpa Docker)

1. **Pasang dependensi runtime aplikasi web:**
   ```bash
   pip install -r uts/deploy/requirements.txt
   ```
2. **Jalankan Streamlit pada port `8059`:**
   ```bash
   streamlit run uts/deploy/app.py --server.port=8059
   ```
3. Buka `http://localhost:8059` di browser.

---

## 📦 Informasi Dataset & Aset Aplikasi

- Seluruh dataset hasil analisis (berkas CSV *Single Source of Truth* untuk evaluasi k-NN Poligon & Piksel) dan peta interaktif Folium (`map_lulc.html`, `map_lulc_predicted.html`, `peta_crawling_lulc_jatim.html`) **sudah disertakan langsung** di dalam folder `uts/deploy/`.
- Tidak diperlukan pengunduhan dataset atau model tambahan dari sumber eksternal untuk menjalankan dashboard web.

---

## 🌐 Tautan Terkait
- **Repositori GitHub:** [https://github.com/muhammadainulfuady/PSD](https://github.com/muhammadainulfuady/PSD)
- **Live Streamlit Cloud:** [https://lulc-jatim.streamlit.app/](https://lulc-jatim.streamlit.app/)
