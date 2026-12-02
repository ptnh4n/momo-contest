FROM python:3.12-slim-bookworm AS backend
WORKDIR /srv/safepay
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SAFEPAY_DB_PATH=/data/safepay.sqlite
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app app
COPY ml/__init__.py ml/__init__.py
COPY ml/gatekeeper/__init__.py ml/gatekeeper/__init__.py
COPY ml/gatekeeper/preprocessing.py ml/gatekeeper/preprocessing.py
COPY ml/gatekeeper/calibrate.py ml/gatekeeper/calibrate.py
COPY ml/gatekeeper/inference.py ml/gatekeeper/inference.py
COPY ml/gatekeeper/feature_schema.json ml/gatekeeper/feature_schema.json
COPY ml/gatekeeper/artifacts/gatekeeper_int8.onnx ml/gatekeeper/artifacts/gatekeeper_int8.onnx
COPY ml/gatekeeper/artifacts/calibration.json ml/gatekeeper/artifacts/calibration.json
COPY ml/gatekeeper/tokenizer/safepay_spm.model ml/gatekeeper/tokenizer/safepay_spm.model
COPY ml/gatekeeper/tokenizer/tokenizer_config.json ml/gatekeeper/tokenizer/tokenizer_config.json
RUN mkdir -p /data
EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn app.wallet.api:app --host 0.0.0.0 --port ${PORT:-8000}"]

FROM node:24-bookworm-slim AS node-runtime

FROM node-runtime AS frontend
WORKDIR /srv/safepay
ENV NEXT_TELEMETRY_DISABLED=1
ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
ARG SAFEPAY_BACKEND_PROXY_ORIGIN
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL} SAFEPAY_BACKEND_PROXY_ORIGIN=${SAFEPAY_BACKEND_PROXY_ORIGIN}
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend .
RUN npm run build
EXPOSE 3000
CMD ["npm", "run", "start", "--", "--hostname", "0.0.0.0"]

FROM backend AS cloud
COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=frontend /srv/safepay /srv/safepay/frontend
COPY deploy/start-cloud.sh deploy/start-cloud.sh
ENV NEXT_TELEMETRY_DISABLED=1 SAFEPAY_BACKEND_PROXY_ORIGIN=http://127.0.0.1:8000 SAFEPAY_OCR_THREADS=1
RUN python -c "from app.orchestrator.ocr import prewarm_rapidocr; prewarm_rapidocr()"
EXPOSE 10000
CMD ["bash", "deploy/start-cloud.sh"]
