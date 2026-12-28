FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /srv/backend
ENV EMBED_CACHE=/srv/models PYTHONUNBUFFERED=1 EMBED_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./
# Download the embedding model and build the index now, so the app starts fast
# and does not depend on persistent storage.
RUN python -c "from app.retriever import load_retriever; load_retriever()"
ENV HF_HUB_OFFLINE=1
COPY --from=web /web/dist /srv/frontend/dist
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
