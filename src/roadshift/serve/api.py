"""API d'inférence : détection de dégradations de chaussée sur une photo.

    ROADSHIFT_MODEL=models/yolo11s_s1_fp32.onnx uvicorn roadshift.serve.api:app --port 8000

Variables d'environnement : ROADSHIFT_MODEL (chemin du modèle ONNX), ROADSHIFT_THREADS (threads CPU),
ROADSHIFT_MAX_MB (taille maximale d'une image, 10 par défaut).
"""

from __future__ import annotations

import hashlib
import io
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, ImageOps

from roadshift.serve.detector import DEFAULT_CONF, Detector

DESCRIPTIONS = {"D00": "fissure longitudinale", "D10": "fissure transversale", "D20": "faïençage",
                "D40": "nid-de-poule"}  # fmt: skip
MODEL_ENV = "ROADSHIFT_MODEL"


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    path = Path(os.environ.get(MODEL_ENV, "/models/yolo11s_s1_fp32.onnx"))
    if not path.exists():
        raise RuntimeError(f"modèle introuvable : {path} (variable {MODEL_ENV})")
    threads = int(os.environ["ROADSHIFT_THREADS"]) if os.environ.get("ROADSHIFT_THREADS") else None
    return Detector(path, threads)


@lru_cache(maxsize=1)
def model_sha256() -> str:
    return hashlib.sha256(get_detector().path.read_bytes()).hexdigest()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_detector()  # charge le modèle au démarrage : une erreur de chemin se voit tout de suite
    yield


app = FastAPI(title="road-damage-shift", version="0.1.0", lifespan=lifespan,
              description="Détection de dégradations de chaussée (RDD2022, YOLO11s, ONNX FP32 sur CPU).")  # fmt: skip


def read_image(data: bytes) -> np.ndarray:
    """Octets -> tableau RGB uint8, orientation EXIF appliquée (photos de téléphone)."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:  # toute erreur de décodage (format inconnu, fichier tronqué, greffon absent) : 400
        raise HTTPException(status_code=400, detail="fichier illisible : image JPEG, PNG ou WebP attendue") from e
    return np.asarray(img)


@app.get("/health")
def health(det: Detector = Depends(get_detector)) -> dict:
    return {"status": "ok", "model": det.path.name}


@app.get("/model")
def model(det: Detector = Depends(get_detector)) -> dict:
    return {
        "file": det.path.name,
        "sha256": model_sha256(),
        "input_size": det.imgsz,
        "classes": {det.names[i]: DESCRIPTIONS.get(det.names[i], "") for i in sorted(det.names)},
        "default_conf": DEFAULT_CONF,
        "trained_on": "RDD2022 Japon + Inde + Tchéquie (voir le README pour les performances par pays)",
        "license": det.metadata.get("license", ""),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="photo de route (JPEG, PNG, WebP)"),
    conf: float = Query(DEFAULT_CONF, gt=0, lt=1, description="seuil de confiance (0,18 = seuil du F1)"),
    det: Detector = Depends(get_detector),
) -> dict:
    max_mb = float(os.environ.get("ROADSHIFT_MAX_MB", 10))
    data = await file.read()
    if len(data) > max_mb * 1e6:
        raise HTTPException(status_code=413, detail=f"image trop lourde (> {max_mb:g} Mo)")
    out = det.predict(read_image(data), conf=conf)
    for d in out["detections"]:
        d["description"] = DESCRIPTIONS.get(d["label"], "")
    return {"filename": file.filename, **out}
