"""Détecteur ONNX sans Ultralytics ni PyTorch : onnxruntime + numpy + OpenCV.

Reproduit la chaîne de prédiction d'Ultralytics pour un modèle YOLO11 exporté en ONNX statique (sortie
[1, 4 + nc, N]) : letterbox (redimensionnement bilinéaire OpenCV, bordure 114, mêmes arrondis), puis seuil de
confiance, NMS par classe (IoU 0,7), 300 boîtes au plus, retour aux coordonnées de l'image. L'équivalence avec
Ultralytics est vérifiée par tests/test_serve.py (sur un modèle jouet) et sur le vrai modèle (README).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roadshift.eval.metrics import nms

DEFAULT_CONF = 0.18  # seuil du F1 choisi sur la validation source (S1)


@dataclass
class Letterbox:
    tensor: np.ndarray  # float32 1x3xSxS dans [0, 1]
    ratio: tuple[float, float]  # (x, y) : taille redimensionnée arrondie / taille d'origine, par axe
    pad: tuple[int, int]  # (gauche, haut)


def letterbox(img_rgb: np.ndarray, size: int = 640, fill: int = 114) -> Letterbox:
    """Même calcul que ultralytics.data.augment.LetterBox (auto=False, center=True, scaleup=True)."""
    import cv2

    h, w = img_rgb.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    img = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img_rgb
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(fill, fill, fill))
    t = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return Letterbox(t, (nw / w, nh / h), (left, top))  # rapports par axe, comme ultralytics scale_boxes


def postprocess(out: np.ndarray, lb: Letterbox, orig_hw: tuple[int, int], conf: float = DEFAULT_CONF,
                iou: float = 0.7, max_det: int = 300, max_nms: int = 30000):  # fmt: skip
    """Sortie brute [4 + nc, N] -> (classes, boîtes xyxy dans l'image d'origine, scores), triés par score."""
    scores = out[4:].T  # [N, nc]
    cls = scores.argmax(1)
    sc = scores[np.arange(len(scores)), cls]
    keep = np.where(sc > conf)[0]
    keep = keep[np.argsort(-sc[keep], kind="stable")][:max_nms]
    cx, cy, bw, bh = out[:4, keep]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    cls, sc = cls[keep], sc[keep]
    offset = cls[:, None] * 7680.0  # NMS par classe : boîtes de classes différentes décalées (comme Ultralytics)
    k = nms(xyxy + offset, sc, iou)[:max_det] if len(sc) else np.zeros(0, dtype=int)
    xyxy, cls, sc = xyxy[k], cls[k], sc[k]
    left, top = lb.pad
    rx, ry = lb.ratio
    xyxy = (xyxy - [left, top, left, top]) / [rx, ry, rx, ry]
    h, w = orig_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return cls, xyxy, sc


class Detector:
    def __init__(self, model_path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.path = Path(model_path)
        self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = {int(k): v for k, v in ast.literal_eval(meta.get("names", "{}")).items()}
        self.imgsz = int(self.session.get_inputs()[0].shape[-1])
        self.metadata = meta

    def predict(self, img_rgb: np.ndarray, conf: float = DEFAULT_CONF, iou: float = 0.7, max_det: int = 300) -> dict:
        """img_rgb : tableau uint8 HxWx3. Renvoie un dict sérialisable en JSON."""
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError("image RGB attendue (H x W x 3)")
        t0 = time.perf_counter()
        lb = letterbox(img_rgb, self.imgsz)
        out = self.session.run(None, {self.input_name: lb.tensor})[0][0]
        cls, xyxy, sc = postprocess(out, lb, img_rgb.shape[:2], conf, iou, max_det)
        ms = (time.perf_counter() - t0) * 1000
        dets = [{"class_id": int(c), "label": self.names.get(int(c), str(c)), "score": round(float(s), 4),
                 "box": [round(float(v), 1) for v in b]} for c, b, s in zip(cls, xyxy, sc, strict=True)]  # fmt: skip
        return {"detections": dets, "image_size": [int(img_rgb.shape[1]), int(img_rgb.shape[0])],
                "conf": conf, "inference_ms": round(ms, 1)}  # fmt: skip
