# ==============================================================================
# Dockerfile: Dashboard Klasifikasi Tutupan Lahan (LULC) Jawa Timur (Streamlit)
# Base Image: Python 3.12-slim-bookworm (ringan, khusus runtime web Streamlit)
# ==============================================================================

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8059

# Install curl untuk healthcheck kontainer di server lab (Proxmox)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Gunakan requirements runtime Streamlit agar build ringan (tanpa Jupyter Book/Sphinx)
COPY uts/deploy/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin konfigurasi Streamlit dan seluruh aset dashboard (CSV & peta Folium)
COPY .streamlit/ ./.streamlit/
COPY uts/deploy/ ./uts/deploy/

# Buka 1 port sesuai ketentuan server lab (Port 8059)
EXPOSE 8059

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8059/_stcore/health || exit 1

CMD ["streamlit", "run", "uts/deploy/app.py", "--server.port=8059", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
