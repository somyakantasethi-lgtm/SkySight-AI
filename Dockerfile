# SkySight AI - single-service image (FastAPI API + built React dashboard).
# Build:  docker build -t skysight-ai .
# Run:    docker run --rm -p 8000:8000 -v skysight-data:/app/data skysight-ai

FROM node:20-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SKYSIGHT_HOST=0.0.0.0 \
    SKYSIGHT_PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
COPY --from=web /web/dist ./frontend/dist

EXPOSE 8000
CMD ["python", "-m", "scripts.run_web", "--host", "0.0.0.0", "--port", "8000"]
