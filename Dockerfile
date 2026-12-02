# API d'inférence road-damage-shift : ONNX FP32 sur CPU, sans PyTorch ni Ultralytics.
#   docker build -t road-damage-shift-api .
#   docker run --rm -p 8000:8000 -v "<dossier du modèle>:/models:ro" road-damage-shift-api
# Le modèle (yolo11s_s1_fp32.onnx, sorti du notebook 04) n'est pas dans l'image : il est monté en lecture seule.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ROADSHIFT_MODEL=/models/yolo11s_s1_fp32.onnx

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]" && useradd --create-home --uid 1000 app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "roadshift.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
