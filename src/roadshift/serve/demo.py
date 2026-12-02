"""Démo Gradio : déposer une photo de route, voir les dégradations détectées.

    ROADSHIFT_MODEL=models/yolo11s_s1_fp32.onnx python -m roadshift.serve.demo

Même détecteur que l'API (ONNX FP32 sur CPU). Chaque boîte porte le nom de sa classe : l'identité ne repose
pas sur la couleur seule.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from roadshift.serve.api import DESCRIPTIONS
from roadshift.serve.detector import DEFAULT_CONF, Detector

COLORS = {"D00": "#2a78d6", "D10": "#eb6834", "D20": "#1baf7a", "D40": "#c22f7a"}
SOURCE_URL = "https://github.com/YounesElMajdoubi/road-damage-shift"


def annotate(img_rgb: np.ndarray, detections: list[dict]) -> Image.Image:
    """Dessine les boîtes et leur étiquette (classe, score) sur une copie de l'image."""
    img = Image.fromarray(img_rgb).copy()
    draw = ImageDraw.Draw(img)
    width = max(2, round(max(img.size) / 300))
    font = ImageFont.load_default(size=max(12, round(max(img.size) / 45)))
    dets = sorted(detections, key=lambda d: -d["score"])
    for d in dets:
        draw.rectangle(d["box"], outline=COLORS.get(d["label"], "#ffffff"), width=width)
    texts = [f"{d['label']} {d['score']:.2f}" for d in dets]
    sizes = []
    for t in texts:
        b = draw.textbbox((0, 0), t, font=font)
        sizes.append((b[2] - b[0] + 4, b[3] - b[1] + 4))
    for d, t, (x, y, _, _) in zip(dets, texts, place_labels([d["box"] for d in dets], sizes), strict=True):
        draw.rectangle(draw.textbbox((x + 2, y + 2), t, font=font), fill=COLORS.get(d["label"], "#ffffff"))
        draw.text((x + 2, y + 2), t, fill="white", font=font)
    return img


def place_labels(boxes: list, sizes: list[tuple[float, float]]) -> list[tuple[float, float, float, float]]:
    """Rectangles (x1, y1, x2, y2) des étiquettes : juste au-dessus de chaque boîte, décalés vers le bas tant
    qu'ils chevauchent une étiquette déjà placée (boîtes dans l'ordre de priorité)."""
    placed: list[tuple[float, float, float, float]] = []
    for (x1, y1, *_), (w, h) in zip(boxes, sizes, strict=True):
        r = (x1, max(0.0, y1 - h), x1 + w, max(0.0, y1 - h) + h)
        while any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed):
            r = (r[0], r[1] + h, r[2], r[3] + h)
        placed.append(r)
    return placed


def rows(detections: list[dict]) -> list[list]:
    return [[d["label"], DESCRIPTIONS.get(d["label"], ""), round(d["score"], 3)] for d in detections]


def build(detector: Detector, source_url: str = SOURCE_URL):
    import gradio as gr

    def run(image, conf):
        if image is None:
            return None, [], "Déposez une photo de route."
        out = detector.predict(np.asarray(image.convert("RGB")), conf=conf)
        dets = out["detections"]
        msg = f"{len(dets)} dégradation(s) détectée(s) en {out['inference_ms']:.0f} ms (CPU)."
        return annotate(np.asarray(image.convert("RGB")), dets), rows(dets), msg

    with gr.Blocks(title="road-damage-shift") as demo:
        gr.Markdown("# Détection de dégradations de chaussée\nYOLO11s entraîné sur RDD2022 (Japon, Inde, Tchéquie), "
                    "exporté en ONNX et exécuté sur CPU. Classes : D00 fissure longitudinale, D10 fissure "
                    "transversale, D20 faïençage, D40 nid-de-poule.")  # fmt: skip
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Photo de route")
                conf = gr.Slider(0.05, 0.9, value=DEFAULT_CONF, step=0.01,
                                 label="Seuil de confiance (0,18 = seuil du F1)")  # fmt: skip
                btn = gr.Button("Détecter", variant="primary")
            with gr.Column():
                out_img = gr.Image(type="pil", label="Détections")
                msg = gr.Markdown()
                table = gr.Dataframe(headers=["classe", "description", "score"], label="Détail")
        btn.click(run, [inp, conf], [out_img, table, msg])
        gr.Markdown("Limites : modèle entraîné sur 3 pays, sur des vues de la route en perspective (les gros plans "
                    "sont mal reconnus) ; performances mesurées par pays dans le README. Outil de démonstration, pas "
                    f"un système d'inspection certifié. Code source (AGPL-3.0) : {source_url}")  # fmt: skip
    return demo


def main() -> None:
    path = Path(os.environ.get("ROADSHIFT_MODEL", "models/yolo11s_s1_fp32.onnx"))
    build(Detector(path)).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))


if __name__ == "__main__":
    main()
